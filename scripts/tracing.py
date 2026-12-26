"""
Неинвазивный модуль трассировки для замеров экономики LLM-пайплайна.

Оборачивает только две тарифицируемые сетевые границы (LLM API и Embedding API)
и добавляет таймаут / прерывание read-only SQLite-запросов без изменения
agents/baseline_memory/, agents/schema/output_schema.py и config.py.
"""

import math
import random
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Literal, NamedTuple, Optional
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import openai  # noqa: E402

import config  # noqa: E402
from db_tools.connection_providers import SQLiteThreadLocalProvider  # noqa: E402

# Значения по умолчанию для лимитов и повторных попыток (§4.1 docs/TRACING_APPROACH.md)
DEFAULT_MAX_RUN_SECONDS = 180.0
DEFAULT_LLM_ATTEMPT_TIMEOUT_S = 60.0
DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S = 30.0
DEFAULT_SQL_QUERY_TIMEOUT_S = 10.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_LLM_CALLS = 20

MAX_BACKOFF_SECONDS = 70.0
MAX_ERROR_MESSAGE_LENGTH = 200
SQLITE_PROGRESS_HANDLER_STEPS = 10_000

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_URL_PATTERN = re.compile(r"(?:https?|socks5h?)://\S+")
_AUTH_HEADER_PATTERN = re.compile(r"(?:Bearer|Basic)\s+\S+")
# Граница слева защищает обычные слова вроде task-123 и disk-error
_SK_KEY_PATTERN = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]+")


class RunStopped(Exception):
    """Управляемая остановка запуска при достижении лимита или ошибке."""

    def __init__(
        self,
        status: Literal["limit_reached", "error"],
        stop_reason: str,
        error: Optional[dict[str, Any]] = None,
    ) -> None:
        self.status = status
        self.stop_reason = stop_reason
        self.error = error
        detail = "" if error is None else f": {error.get('message', '')}"
        super().__init__(f"{stop_reason}{detail}")


class FatalAuthBillingError(Exception):
    """Фатальная ошибка авторизации или биллинга (401/402/insufficient_quota)."""

    def __init__(self, error: dict[str, Any]) -> None:
        self.error = error
        super().__init__(f"fatal auth/billing error: {error.get('message', '')}")


class ProviderPayloadError(NamedTuple):
    """Ошибка из тела HTTP-200 ответа провайдера или невалидной структуры ответа."""

    status_code: Optional[int]
    code_str: Optional[str]
    message: str


def _safe_int_code(value: Any) -> Optional[int]:
    """Безопасно приводит код ошибки/статуса к int, отбрасывая bool и NaN."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _collect_redaction_literals(extra_secrets: Iterable[str]) -> list[str]:
    """Собирает уникальные литералы для редактирования, отсортированные longest-first."""
    candidates: list[str] = [
        config.API_KEY,
        config.EMBEDDING_API_KEY,
        config.BASE_URL,
        config.EMBEDDING_BASE_URL,
        *extra_secrets,
    ]
    secrets: set[str] = set()

    for raw in candidates:
        if not isinstance(raw, str) or not raw or raw == "EMPTY":
            continue
        secrets.add(raw)
        if "://" in raw:
            parsed = urlparse(raw)
            if parsed.netloc:
                secrets.add(parsed.netloc)
            if parsed.hostname and parsed.hostname not in _LOOPBACK_HOSTS:
                secrets.add(parsed.hostname)

    for path in (PROJECT_ROOT, PROJECT_ROOT.resolve(), Path.home(), Path.home().resolve()):
        path_str = str(path)
        if path_str and path_str != "EMPTY":
            secrets.add(path_str)

    return sorted(secrets, key=len, reverse=True)


def sanitize_error(
    exc: Exception | ProviderPayloadError,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Обезличивает исключение или ошибку провайдера: сначала редактирование, затем усечение."""
    status_code = _safe_int_code(getattr(exc, "status_code", None))
    raw_message = exc.message if isinstance(exc, ProviderPayloadError) else str(exc)

    if isinstance(exc, BaseException) and exc.__cause__ is not None:
        cause = exc.__cause__
        if status_code is None:
            status_code = _safe_int_code(getattr(cause, "status_code", None))
        cause_msg = str(cause)
        if cause_msg:
            raw_message = f"{raw_message} (cause: {type(cause).__name__}: {cause_msg})"

    text = raw_message
    # Сначала целиком убираем URL, чтобы замена префикса BASE_URL не оставила путь и query-строку
    text = _URL_PATTERN.sub("[REDACTED]", text)
    for secret in _collect_redaction_literals(extra_secrets):
        text = text.replace(secret, "[REDACTED]")

    text = _AUTH_HEADER_PATTERN.sub("[REDACTED]", text)
    text = _SK_KEY_PATTERN.sub("[REDACTED]", text)

    if len(text) > MAX_ERROR_MESSAGE_LENGTH:
        text = text[:MAX_ERROR_MESSAGE_LENGTH]

    return {
        "type": type(exc).__name__,
        "status_code": status_code,
        "message": text,
    }


class RunTrace:
    """Потокобезопасный журнал вызовов и состояния прерывания одного запуска кейса."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.llm_calls: list[dict[str, Any]] = []
        self.embedding_calls: list[dict[str, Any]] = []
        self._llm_seq = 0
        self._emb_seq = 0
        self._abort_error: Optional[Exception] = None

    def next_llm_seq(self) -> int:
        """Выдаёт следующий 1-based номер логического LLM-вызова."""
        with self._lock:
            self._llm_seq += 1
            return self._llm_seq

    def next_emb_seq(self) -> int:
        """Выдаёт следующий 1-based номер логического вызова эмбеддингов."""
        with self._lock:
            self._emb_seq += 1
            return self._emb_seq

    def record_llm_call(self, rec: dict[str, Any]) -> None:
        """Сохраняет запись о попытке LLM-вызова."""
        with self._lock:
            self.llm_calls.append(rec)

    def record_embedding_call(self, rec: dict[str, Any]) -> None:
        """Сохраняет запись о попытке вызова эмбеддингов."""
        with self._lock:
            self.embedding_calls.append(rec)

    def set_abort(self, exc: Exception) -> None:
        """Фиксирует причину прерывания с приоритетом FatalAuthBillingError > RunStopped."""
        with self._lock:
            if self._abort_error is None:
                self._abort_error = exc
            elif isinstance(exc, FatalAuthBillingError) and not isinstance(
                self._abort_error, FatalAuthBillingError
            ):
                self._abort_error = exc
        self.stop_event.set()

    def raise_if_aborted(self) -> None:
        """Повторно поднимает сохранённую ошибку прерывания, если она была установлена."""
        with self._lock:
            err = self._abort_error
        if err is not None:
            raise err

    def llm_logical_calls(self) -> int:
        """Возвращает количество логических LLM-вызовов (по уникальным seq / счётчику)."""
        with self._lock:
            recorded_seqs = {c["seq"] for c in self.llm_calls if "seq" in c}
            return max(self._llm_seq, len(recorded_seqs))


def _extract_error_payload(err_obj: Any) -> ProviderPayloadError:
    """Преобразует поле error из model_extra в ProviderPayloadError."""
    if isinstance(err_obj, dict):
        raw_code = err_obj.get("code")
        raw_type = err_obj.get("type")
        parts = [str(v) for v in (raw_code, raw_type) if v is not None and str(v)]
        return ProviderPayloadError(
            status_code=_safe_int_code(raw_code),
            code_str=" ".join(parts) or None,
            message=str(err_obj.get("message") or err_obj),
        )
    return ProviderPayloadError(status_code=None, code_str=None, message=str(err_obj))


def _check_llm_resp(resp: Any) -> Optional[ProviderPayloadError]:
    """Проверяет HTTP-200 ответ chat.completions на скрытую ошибку провайдера."""
    top_err = (getattr(resp, "model_extra", None) or {}).get("error")
    if top_err:
        return _extract_error_payload(top_err)

    choices = getattr(resp, "choices", None)
    if not choices:
        return ProviderPayloadError(
            status_code=None,
            code_str="missing_choices",
            message="missing choices in LLM response",
        )

    choice = choices[0]
    if getattr(choice, "finish_reason", None) == "error":
        choice_err = (getattr(choice, "model_extra", None) or {}).get("error")
        if choice_err:
            return _extract_error_payload(choice_err)
        return ProviderPayloadError(
            status_code=None,
            code_str="choice_error",
            message="choice finish_reason=error",
        )

    if getattr(choice, "message", None) is None:
        return ProviderPayloadError(
            status_code=None,
            code_str="missing_message",
            message="missing message in LLM response",
        )

    return None


def _check_emb_resp(resp: Any, expected_count: int) -> Optional[ProviderPayloadError]:
    """Проверяет HTTP-200 ответ embeddings.create на скрытую ошибку и длину data."""
    top_err = (getattr(resp, "model_extra", None) or {}).get("error")
    if top_err:
        return _extract_error_payload(top_err)

    data = getattr(resp, "data", None)
    if not data or len(data) != expected_count:
        got = 0 if not data else len(data)
        return ProviderPayloadError(
            status_code=None,
            code_str="invalid_embedding_data",
            message=f"expected {expected_count} embeddings, got {got}",
        )

    return None


def _extract_error_code_str(err: Exception | ProviderPayloadError) -> str:
    """Извлекает строковое представление code/type ошибки для проверки insufficient_quota."""
    if isinstance(err, ProviderPayloadError):
        return (err.code_str or "").lower()

    parts: list[str] = []
    for attr in ("code", "type"):
        val = getattr(err, attr, None)
        if val is not None:
            parts.append(str(val))

    body = getattr(err, "body", None)
    if isinstance(body, dict):
        for container in (body, body.get("error")):
            if isinstance(container, dict):
                for key in ("code", "type"):
                    val = container.get(key)
                    if val is not None:
                        parts.append(str(val))

    return " ".join(parts).lower()


def _is_auth_billing(err: Exception | ProviderPayloadError) -> bool:
    """Определяет фатальную ошибку авторизации или исчерпания баланса."""
    status_code = _safe_int_code(getattr(err, "status_code", None))
    if status_code in (401, 402):
        return True
    return status_code == 429 and "insufficient_quota" in _extract_error_code_str(err)


def _is_retryable(err: Exception | ProviderPayloadError) -> bool:
    """Определяет, допускается ли повторная попытка для данной ошибки."""
    if isinstance(err, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    if isinstance(err, ProviderPayloadError):
        if err.status_code is None:
            return True
        return err.status_code in (408, 429) or err.status_code >= 500
    if isinstance(err, openai.APIStatusError):
        status_code = getattr(err, "status_code", None)
        return (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and (status_code in (408, 429) or status_code >= 500)
        )
    return False


def _parse_retry_after(err: Exception | ProviderPayloadError, attempt: int) -> float:
    """Вычисляет задержку повтора по Retry-After или экспоненциальному backoff с jitter."""
    base = float(min(2 ** (attempt - 1), 16))
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        raw = headers.get("retry-after")
        if raw is None:
            raw = headers.get("Retry-After")
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0:
                    base = val
            except (TypeError, ValueError):
                pass
    return min(base, MAX_BACKOFF_SECONDS) + random.uniform(0, 1)


def _call_with_retry(
    call_fn: Callable[[float], Any],
    check_resp: Callable[[Any], Optional[ProviderPayloadError]],
    record_fn: Callable[[int, Any, Optional[Exception | ProviderPayloadError], float, float], None],
    *,
    trace: RunTrace,
    deadline: float,
    attempt_timeout_s: float,
    max_retries: int,
    failure_reason: Optional[str] = None,
    extra_secrets: Iterable[str] = (),
) -> Any:
    """Единый исполнитель сетевых попыток с дедлайном, backoff, записью и классификацией ошибок."""
    secrets = tuple(extra_secrets)
    pending_backoff_s = 0.0

    for attempt in range(1, max_retries + 2):
        trace.raise_if_aborted()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RunStopped("limit_reached", "run_timeout")

        timeout = float(min(attempt_timeout_s, remaining))
        t0 = time.perf_counter()
        resp: Any = None
        err: Optional[Exception | ProviderPayloadError] = None
        try:
            resp = call_fn(timeout)
            err = check_resp(resp)
        except Exception as exc:
            err = exc
        duration_s = time.perf_counter() - t0
        record_fn(attempt, resp, err, duration_s, pending_backoff_s)

        if err is None:
            return resp

        if _is_auth_billing(err):
            fatal = FatalAuthBillingError(sanitize_error(err, secrets))
            trace.set_abort(fatal)
            raise fatal

        retryable = _is_retryable(err)
        if not retryable or attempt > max_retries:
            reason = failure_reason or ("api_transient" if retryable else "api_client_error")
            raise RunStopped("error", reason, sanitize_error(err, secrets))

        backoff_s = _parse_retry_after(err, attempt)
        if backoff_s >= deadline - time.monotonic():
            raise RunStopped("limit_reached", "run_timeout")
        trace.stop_event.wait(backoff_s)
        trace.raise_if_aborted()
        pending_backoff_s = backoff_s

    raise RuntimeError("unreachable retry loop exit")


class _TracingLLMClient:
    """Тонкая обёртка вокруг OpenAI-совместимого клиента chat.completions."""

    def __init__(
        self,
        raw_client: Any,
        trace: RunTrace,
        *,
        deadline: float,
        provider: str,
        max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
        attempt_timeout_s: float = DEFAULT_LLM_ATTEMPT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        extra_secrets: Iterable[str] = (),
        pinned_provider: Optional[str] = None,
        omit_temperature: bool = False,
    ) -> None:
        self._raw_client = raw_client
        self._trace = trace
        self._deadline = deadline
        self._provider = provider
        self._max_llm_calls = max_llm_calls
        self._attempt_timeout_s = attempt_timeout_s
        self._max_retries = max_retries
        self._extra_secrets = tuple(extra_secrets)
        self._pinned_provider = pinned_provider
        self._omit_temperature = omit_temperature
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        # Шаг 0: сохранённый аборт проверяем до max_llm_calls, чтобы не скрыть фатальную ошибку
        self._trace.raise_if_aborted()
        if self._trace.llm_logical_calls() >= self._max_llm_calls:
            raise RunStopped("limit_reached", "max_llm_calls")

        seq = self._trace.next_llm_seq()
        call_kwargs = dict(kwargs)
        if self._omit_temperature:
            call_kwargs.pop("temperature", None)
        if self._provider.lower() == "openrouter":
            extra_body = dict(call_kwargs.get("extra_body") or {})
            extra_body["usage"] = {"include": True}
            if isinstance(self._pinned_provider, str) and self._pinned_provider:
                extra_body["provider"] = {"only": [self._pinned_provider]}
            call_kwargs["extra_body"] = extra_body

        requested_model = call_kwargs.get("model")

        def record_fn(
            attempt: int,
            resp: Any,
            err: Optional[Exception | ProviderPayloadError],
            duration_s: float,
            backoff_s: float,
        ) -> None:
            usage = getattr(resp, "usage", None)
            pt = getattr(usage, "prompt_tokens_details", None)
            ct = getattr(usage, "completion_tokens_details", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
            completion_tokens = (
                getattr(usage, "completion_tokens", None) if usage is not None else None
            )
            usage_missing = usage is None or prompt_tokens is None or completion_tokens is None

            choices = getattr(resp, "choices", None)
            choice = choices[0] if choices else None
            message = getattr(choice, "message", None) if choice is not None else None
            tool_calls = getattr(message, "tool_calls", None) if message is not None else None

            resp_extra = getattr(resp, "model_extra", None) or {}
            raw_upstream = resp_extra.get("provider")
            upstream_provider = (
                raw_upstream.lower()
                if isinstance(raw_upstream, str) and raw_upstream
                else None
            )
            usage_extra = getattr(usage, "model_extra", None) or {}

            self._trace.record_llm_call(
                {
                    "seq": seq,
                    "attempt": attempt,
                    "status": "ok" if err is None else "error",
                    "duration_s": duration_s,
                    "backoff_s": backoff_s,
                    "requested_model": requested_model,
                    "response_model": getattr(resp, "model", None) if resp is not None else None,
                    "upstream_provider": upstream_provider if resp is not None else None,
                    "input_tokens": prompt_tokens or 0,
                    "cached_input_tokens": getattr(pt, "cached_tokens", None) or 0,
                    "output_tokens": completion_tokens or 0,
                    "reasoning_output_tokens": getattr(ct, "reasoning_tokens", None) or 0,
                    "usage_missing": usage_missing,
                    "finish_reason": getattr(choice, "finish_reason", None) if err is None else None,
                    "tool_calls_count": len(tool_calls) if (err is None and tool_calls) else 0,
                    "provider_cost_usd": usage_extra.get("cost"),
                    "error": sanitize_error(err, self._extra_secrets) if err is not None else None,
                }
            )

        resp = _call_with_retry(
            lambda timeout: self._raw_client.chat.completions.create(**call_kwargs, timeout=timeout),
            _check_llm_resp,
            record_fn,
            trace=self._trace,
            deadline=self._deadline,
            attempt_timeout_s=self._attempt_timeout_s,
            max_retries=self._max_retries,
            extra_secrets=self._extra_secrets,
        )

        choice = resp.choices[0]
        message = choice.message
        if getattr(choice, "finish_reason", None) == "length":
            raise RunStopped(
                "error",
                "length_truncated",
                {"type": "LengthTruncated", "status_code": None, "message": "finish_reason=length"},
            )
        if (
            not getattr(message, "tool_calls", None)
            and (getattr(message, "content", None) or "").strip() == ""
        ):
            raise RunStopped(
                "error",
                "empty_response",
                {"type": "EmptyResponse", "status_code": None, "message": "empty assistant message"},
            )
        return resp


class _TracingOpenAIEmbedder:
    """Адаптер OpenAI-совместимого эмбеддера с журналированием и передачей аборта в RunTrace."""

    def __init__(
        self,
        client: Any,
        model: str,
        trace: RunTrace,
        *,
        deadline: float,
        attempt_timeout_s: float = DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        self._client = client
        self._model = model
        self._trace = trace
        self._deadline = deadline
        self._attempt_timeout_s = attempt_timeout_s
        self._max_retries = max_retries
        self._extra_secrets = tuple(extra_secrets)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Возвращает эмбеддинги для списка текстов, записывая все попытки и сохраняя аборт."""
        seq = self._trace.next_emb_seq()

        def record_fn(
            attempt: int,
            resp: Any,
            err: Optional[Exception | ProviderPayloadError],
            duration_s: float,
            backoff_s: float,
        ) -> None:
            usage = getattr(resp, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
            total_tokens = getattr(usage, "total_tokens", None) if usage is not None else None
            usage_missing = usage is None or (prompt_tokens is None and total_tokens is None)
            usage_extra = getattr(usage, "model_extra", None) or {}

            self._trace.record_embedding_call(
                {
                    "seq": seq,
                    "attempt": attempt,
                    "status": "ok" if err is None else "error",
                    "duration_s": duration_s,
                    "backoff_s": backoff_s,
                    "model": self._model,
                    "texts_count": len(texts),
                    "input_tokens": prompt_tokens or total_tokens or 0,
                    "usage_missing": usage_missing,
                    "provider_cost_usd": usage_extra.get("cost"),
                    "error": sanitize_error(err, self._extra_secrets) if err is not None else None,
                }
            )

        try:
            resp = _call_with_retry(
                lambda timeout: self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                    timeout=timeout,
                ),
                lambda r: _check_emb_resp(r, len(texts)),
                record_fn,
                trace=self._trace,
                deadline=self._deadline,
                attempt_timeout_s=self._attempt_timeout_s,
                max_retries=self._max_retries,
                failure_reason="embedding_failed",
                extra_secrets=self._extra_secrets,
            )
        except (FatalAuthBillingError, RunStopped) as exc:
            # SearchTablesTool.run() глотает Exception, поэтому сохраняем аборт в RunTrace
            self._trace.set_abort(exc)
            raise

        return [item.embedding for item in resp.data]


class DeadlineSQLiteProvider(SQLiteThreadLocalProvider):
    """Провайдер read-only SQLite-соединений с таймаутом запроса и прерыванием по stop_event."""

    def __init__(
        self,
        db_path: str,
        trace: RunTrace,
        run_deadline: float,
        sql_query_timeout_s: float = DEFAULT_SQL_QUERY_TIMEOUT_S,
    ) -> None:
        super().__init__(db_path)
        self._trace = trace
        self._run_deadline = run_deadline
        self._sql_query_timeout_s = sql_query_timeout_s

    def get_connection(self) -> sqlite3.Connection:
        """Возвращает mode=ro соединение и навешивает progress_handler на текущий запрос."""
        conn = super().get_connection()
        query_deadline = min(self._run_deadline, time.monotonic() + self._sql_query_timeout_s)
        conn.set_progress_handler(
            lambda: 1 if self._trace.stop_event.is_set() or time.monotonic() > query_deadline else 0,
            SQLITE_PROGRESS_HANDLER_STEPS,
        )
        return conn
