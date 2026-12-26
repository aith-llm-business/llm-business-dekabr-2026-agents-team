"""Unit-тесты для модуля трассировки scripts/tracing.py."""

import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import openai  # noqa: E402

import config  # noqa: E402
from scripts.tracing import (  # noqa: E402
    DeadlineSQLiteProvider,
    FatalAuthBillingError,
    ProviderPayloadError,
    RunStopped,
    RunTrace,
    _TracingLLMClient,
    _TracingOpenAIEmbedder,
    sanitize_error,
)


def _make_status_error(
    status_code: int,
    message: str = "api error",
    *,
    headers: dict[str, str] | None = None,
    body: object | None = None,
    cls: type[openai.APIStatusError] = openai.APIStatusError,
) -> openai.APIStatusError:
    """Создаёт исключение openai.APIStatusError без импорта httpx."""
    response = SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        request=SimpleNamespace(headers={}),
        history=[],
        next_request=None,
    )
    return cls(message, response=response, body=body)  # type: ignore[arg-type]


def _make_llm_response(
    *,
    content: str | None = "ok",
    tool_calls: list | None = None,
    finish_reason: str | None = "stop",
    model: str | None = "qwen/qwen4-35b-a3b",
    prompt_tokens: int | None = 100,
    completion_tokens: int | None = 20,
    cached_tokens: int | None = 0,
    reasoning_tokens: int | None = 0,
    cost: float | None = None,
    provider: str | None = None,
    error: dict | None = None,
    choice_error: dict | None = None,
    include_usage: bool = True,
) -> SimpleNamespace:
    """Строит минимальный объект ответа chat.completions."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice_extra = {"error": choice_error} if choice_error is not None else None
    choice = SimpleNamespace(
        message=message,
        finish_reason=finish_reason,
        model_extra=choice_extra,
    )
    usage = None
    if include_usage:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
            model_extra={"cost": cost} if cost is not None else {},
        )
    resp_extra: dict[str, object] = {}
    if provider is not None:
        resp_extra["provider"] = provider
    if error is not None:
        resp_extra["error"] = error
    return SimpleNamespace(
        choices=[choice],
        model=model,
        usage=usage,
        model_extra=resp_extra,
    )


def _make_emb_response(
    vectors: list[list[float]],
    *,
    prompt_tokens: int | None = 12,
    total_tokens: int | None = 12,
    cost: float | None = None,
    error: dict | None = None,
    include_usage: bool = True,
) -> SimpleNamespace:
    """Строит минимальный объект ответа embeddings.create."""
    usage = None
    if include_usage:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
            model_extra={"cost": cost} if cost is not None else {},
        )
    return SimpleNamespace(
        data=[SimpleNamespace(embedding=vec) for vec in vectors],
        usage=usage,
        model_extra={"error": error} if error is not None else {},
    )


class TestTracing(unittest.TestCase):
    def test_sanitize_error_redacts_before_truncating_and_preserves_model_names(self) -> None:
        long_secret = "SUPER_SECRET_TOKEN_VALUE_1234567890_ABCDEFGHIJ"
        boundary_prefix = "x" * 190
        with (
            patch.object(config, "API_KEY", "cfg_llm_secret_abc"),
            patch.object(config, "EMBEDDING_API_KEY", "cfg_emb_secret_xyz"),
            patch.object(config, "BASE_URL", "https://llm.internal.example:8443/v1"),
            patch.object(config, "EMBEDDING_BASE_URL", "http://localhost:8000/v1"),
        ):
            cause = _make_status_error(502, "upstream cfg_llm_secret_abc failed")
            raw_msg = (
                f"{boundary_prefix}{long_secret} "
                "model=qwen/qwen4-35b-a3b emb=text-embedding-3-small ref=task-123"
            )
            exc = RuntimeError(raw_msg)
            exc.__cause__ = cause
            sanitized = sanitize_error(
                exc,
                extra_secrets=(long_secret, "https://proxy.vendor.test/api"),
            )
            self.assertEqual(set(sanitized.keys()), {"type", "status_code", "message"})
            self.assertEqual(sanitized["type"], "RuntimeError")
            self.assertEqual(sanitized["status_code"], 502)
            self.assertLessEqual(len(sanitized["message"]), 200)
            self.assertNotIn("SUPER_SECRET", sanitized["message"])
            self.assertIn("[REDACTED]", sanitized["message"])

            # Проверяем редактирование секретов, URL, auth-заголовков, путей и сохранение имён моделей
            rich_msg = (
                "err cfg_llm_secret_abc cfg_emb_secret_xyz llm.internal.example "
                "proxy.vendor.test https://user:pw@host.test/v1 socks5h://p.test:1080 "
                "Bearer tok123 Basic b64tok sk-live_abc123 "
                f"{PROJECT_ROOT} {Path.home()} "
                "localhost qwen/qwen4-35b-a3b text-embedding-3-small task-123 EMPTY"
            )
            rich = sanitize_error(
                ProviderPayloadError(status_code=400, code_str="bad_request", message=rich_msg),
                extra_secrets=("https://proxy.vendor.test/api", "EMPTY"),
            )
            msg = rich["message"]
            for leaked in (
                "cfg_llm_secret_abc",
                "cfg_emb_secret_xyz",
                "llm.internal.example",
                "proxy.vendor.test",
                "user:pw@host.test",
                "socks5h://",
                "tok123",
                "b64tok",
                "sk-live_abc123",
                str(PROJECT_ROOT),
                str(Path.home()),
            ):
                self.assertNotIn(leaked, msg)
            self.assertEqual(rich["status_code"], 400)

            model_only = sanitize_error(
                RuntimeError("localhost qwen/qwen4-35b-a3b text-embedding-3-small task-123 EMPTY"),
                extra_secrets=("http://localhost:8000/v1", "EMPTY"),
            )
            self.assertIn("localhost", model_only["message"])
            self.assertIn("qwen/qwen4-35b-a3b", model_only["message"])
            self.assertIn("text-embedding-3-small", model_only["message"])
            self.assertIn("task-123", model_only["message"])
            self.assertIn("EMPTY", model_only["message"])

            cause_check = RuntimeError("outer failure")
            cause_check.__cause__ = ValueError("inner detail")
            with_cause = sanitize_error(cause_check)
            self.assertIn("inner detail", with_cause["message"])

            # Префикс BASE_URL не должен ломать _URL_PATTERN и оставлять путь/query-строку
            prefixed_url = sanitize_error(
                RuntimeError(
                    "POST https://llm.internal.example:8443/v1/chat/completions?api_key=leakme failed"
                ),
            )
            self.assertEqual(prefixed_url["message"], "POST [REDACTED] failed")

    def test_llm_wrapper_raises_abort_before_max_llm_calls(self) -> None:
        raw_calls = 0

        def fake_create(**_kwargs):
            nonlocal raw_calls
            raw_calls += 1
            return _make_llm_response()

        raw_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        trace = RunTrace()
        seq = trace.next_llm_seq()
        trace.record_llm_call({"seq": seq, "attempt": 1, "status": "ok"})
        fatal = FatalAuthBillingError({"type": "Error", "status_code": 402, "message": "no credit"})
        trace.set_abort(fatal)

        client = _TracingLLMClient(
            raw_client,
            trace,
            deadline=time.monotonic() + 30.0,
            provider="disputa",
            max_llm_calls=1,
        )
        with self.assertRaises(FatalAuthBillingError) as ctx:
            client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertIs(ctx.exception, fatal)
        self.assertEqual(raw_calls, 0)

        # Без установленного аборта срабатывает max_llm_calls
        trace2 = RunTrace()
        seq2 = trace2.next_llm_seq()
        trace2.record_llm_call({"seq": seq2, "attempt": 1, "status": "ok"})
        client2 = _TracingLLMClient(
            raw_client,
            trace2,
            deadline=time.monotonic() + 30.0,
            provider="disputa",
            max_llm_calls=1,
        )
        with self.assertRaises(RunStopped) as ctx2:
            client2.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(ctx2.exception.status, "limit_reached")
        self.assertEqual(ctx2.exception.stop_reason, "max_llm_calls")
        self.assertEqual(raw_calls, 0)

        # Аборт embedding_failed также имеет приоритет над max_llm_calls
        trace3 = RunTrace()
        seq3 = trace3.next_llm_seq()
        trace3.record_llm_call({"seq": seq3, "attempt": 1, "status": "ok"})
        emb_err = RunStopped("error", "embedding_failed", {"type": "Err", "status_code": 500, "message": "boom"})
        trace3.set_abort(emb_err)
        client3 = _TracingLLMClient(
            raw_client,
            trace3,
            deadline=time.monotonic() + 30.0,
            provider="disputa",
            max_llm_calls=1,
        )
        with self.assertRaises(RunStopped) as ctx3:
            client3.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(ctx3.exception.stop_reason, "embedding_failed")
        self.assertEqual(raw_calls, 0)

    def test_llm_wrapper_stops_on_first_empty_response_and_records_usage(self) -> None:
        for bad_content in ("", "   ", None):
            with self.subTest(content=bad_content):
                calls = 0

                def fake_create(**_kwargs):
                    nonlocal calls
                    calls += 1
                    return _make_llm_response(
                        content=bad_content,
                        tool_calls=None,
                        finish_reason="stop",
                        prompt_tokens=150,
                        completion_tokens=40,
                        cached_tokens=50,
                        reasoning_tokens=35,
                        cost=0.0012,
                        provider="DeepInfra",
                    )

                raw_client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
                )
                trace = RunTrace()
                client = _TracingLLMClient(
                    raw_client,
                    trace,
                    deadline=time.monotonic() + 30.0,
                    provider="openrouter",
                )
                with self.assertRaises(RunStopped) as ctx:
                    client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
                self.assertEqual(ctx.exception.status, "error")
                self.assertEqual(ctx.exception.stop_reason, "empty_response")
                self.assertEqual(calls, 1)
                self.assertEqual(len(trace.llm_calls), 1)
                rec = trace.llm_calls[0]
                self.assertEqual(rec["status"], "ok")
                self.assertEqual(rec["input_tokens"], 150)
                self.assertEqual(rec["cached_input_tokens"], 50)
                self.assertEqual(rec["output_tokens"], 40)
                self.assertEqual(rec["reasoning_output_tokens"], 35)
                self.assertFalse(rec["usage_missing"])
                self.assertEqual(rec["provider_cost_usd"], 0.0012)
                self.assertEqual(rec["upstream_provider"], "deepinfra")
                self.assertEqual(rec["finish_reason"], "stop")
                self.assertEqual(rec["tool_calls_count"], 0)

    def test_llm_wrapper_stops_on_length_truncated_text_and_tool_calls(self) -> None:
        cases = [
            ("text", "partial answer", None, 0),
            ("tool_calls", None, [SimpleNamespace(id="tc1")], 1),
        ]
        for label, content, tool_calls, expected_tc_count in cases:
            with self.subTest(case=label):
                raw_client = SimpleNamespace(
                    chat=SimpleNamespace(
                        completions=SimpleNamespace(
                            create=lambda **_kwargs: _make_llm_response(
                                content=content,
                                tool_calls=tool_calls,
                                finish_reason="length",
                                prompt_tokens=200,
                                completion_tokens=4096,
                            )
                        )
                    )
                )
                trace = RunTrace()
                client = _TracingLLMClient(
                    raw_client,
                    trace,
                    deadline=time.monotonic() + 30.0,
                    provider="disputa",
                )
                with self.assertRaises(RunStopped) as ctx:
                    client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
                self.assertEqual(ctx.exception.status, "error")
                self.assertEqual(ctx.exception.stop_reason, "length_truncated")
                self.assertEqual(len(trace.llm_calls), 1)
                self.assertEqual(trace.llm_calls[0]["finish_reason"], "length")
                self.assertEqual(trace.llm_calls[0]["tool_calls_count"], expected_tc_count)
                self.assertEqual(trace.llm_calls[0]["output_tokens"], 4096)

    def test_llm_wrapper_handles_openrouter_http200_402_as_fatal_without_retry(self) -> None:
        cases = [
            ("top_level", {"error": {"code": 402, "message": "Insufficient credits"}, "finish_reason": "stop", "choice_error": None}),
            ("choice_error", {"error": None, "finish_reason": "error", "choice_error": {"code": "402", "message": "Payment required"}}),
        ]
        for label, cfg in cases:
            with self.subTest(case=label):
                calls = 0

                def fake_create(**_kwargs):
                    nonlocal calls
                    calls += 1
                    return _make_llm_response(
                        content=None,
                        finish_reason=cfg["finish_reason"],
                        prompt_tokens=11,
                        completion_tokens=0,
                        error=cfg["error"],
                        choice_error=cfg["choice_error"],
                    )

                raw_client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
                )
                trace = RunTrace()
                client = _TracingLLMClient(
                    raw_client,
                    trace,
                    deadline=time.monotonic() + 30.0,
                    provider="openrouter",
                    max_retries=2,
                )
                with self.assertRaises(FatalAuthBillingError) as ctx:
                    client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
                self.assertEqual(ctx.exception.error["status_code"], 402)
                self.assertEqual(calls, 1)
                self.assertTrue(trace.stop_event.is_set())
                with self.assertRaises(FatalAuthBillingError):
                    trace.raise_if_aborted()
                self.assertEqual(len(trace.llm_calls), 1)
                rec = trace.llm_calls[0]
                self.assertEqual(rec["status"], "error")
                self.assertIsNone(rec["finish_reason"])
                self.assertEqual(rec["tool_calls_count"], 0)
                self.assertEqual(rec["input_tokens"], 11)
                self.assertEqual(rec["error"]["status_code"], 402)

    def test_llm_wrapper_retries_transient_502_and_records_backoff_on_attempt_2(self) -> None:
        timeouts: list[float] = []
        calls = 0

        def fake_create(**kwargs):
            nonlocal calls
            calls += 1
            timeouts.append(kwargs["timeout"])
            if calls == 1:
                raise _make_status_error(502, "bad gateway", headers={"Retry-After": "999"})
            return _make_llm_response(content="recovered")

        raw_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        trace = RunTrace()
        waits: list[float] = []
        client = _TracingLLMClient(
            raw_client,
            trace,
            deadline=time.monotonic() + 180.0,
            provider="disputa",
            attempt_timeout_s=60.0,
            max_retries=2,
        )
        with (
            patch.object(trace.stop_event, "wait", side_effect=lambda s: waits.append(s) or False),
            patch("scripts.tracing.random.uniform", return_value=0.25),
        ):
            resp = client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])

        self.assertEqual(resp.choices[0].message.content, "recovered")
        self.assertEqual(calls, 2)
        self.assertEqual(waits, [70.25])
        self.assertTrue(all(isinstance(t, float) and 0 < t <= 60.0 for t in timeouts))
        self.assertEqual(len(trace.llm_calls), 2)
        first, second = trace.llm_calls
        self.assertEqual((first["seq"], first["attempt"], first["status"], first["backoff_s"]), (1, 1, "error", 0.0))
        self.assertIsNone(first["finish_reason"])
        self.assertEqual((second["seq"], second["attempt"], second["status"], second["backoff_s"]), (1, 2, "ok", 70.25))
        self.assertEqual(second["finish_reason"], "stop")

        # Невалидный Retry-After (NaN / строка) откатывается на экспоненциальный backoff 2**(attempt-1)
        bad_header_calls = 0

        def fake_bad_header(**_kwargs):
            nonlocal bad_header_calls
            bad_header_calls += 1
            if bad_header_calls == 1:
                raise _make_status_error(503, "unavailable", headers={"Retry-After": "nan"})
            return _make_llm_response(content="ok")

        trace2 = RunTrace()
        waits2: list[float] = []
        client2 = _TracingLLMClient(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_bad_header))),
            trace2,
            deadline=time.monotonic() + 60.0,
            provider="disputa",
        )
        with (
            patch.object(trace2.stop_event, "wait", side_effect=lambda s: waits2.append(s) or False),
            patch("scripts.tracing.random.uniform", return_value=0.5),
        ):
            client2.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(waits2, [1.5])
        self.assertEqual(trace2.llm_calls[1]["backoff_s"], 1.5)

        # Код 400 не ретрится
        err400_calls = 0

        def fake_400(**_kwargs):
            nonlocal err400_calls
            err400_calls += 1
            raise _make_status_error(400, "bad request")

        trace3 = RunTrace()
        client3 = _TracingLLMClient(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_400))),
            trace3,
            deadline=time.monotonic() + 60.0,
            provider="disputa",
        )
        with self.assertRaises(RunStopped) as ctx3:
            client3.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(err400_calls, 1)
        self.assertEqual(ctx3.exception.status, "error")
        self.assertEqual(ctx3.exception.stop_reason, "api_client_error")

    def test_llm_wrapper_429_insufficient_quota_is_fatal(self) -> None:
        calls = 0

        def fake_quota(**_kwargs):
            nonlocal calls
            calls += 1
            raise _make_status_error(
                429,
                "quota exceeded",
                body={"error": {"code": "insufficient_quota", "type": "insufficient_quota"}},
                cls=openai.RateLimitError,
            )

        trace = RunTrace()
        client = _TracingLLMClient(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_quota))),
            trace,
            deadline=time.monotonic() + 60.0,
            provider="disputa",
            max_retries=2,
        )
        with self.assertRaises(FatalAuthBillingError):
            client.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(calls, 1)
        self.assertTrue(trace.stop_event.is_set())

        # Обычный 429 без insufficient_quota ретрится и при исчерпании попыток даёт api_transient
        rl_calls = 0

        def fake_rl(**_kwargs):
            nonlocal rl_calls
            rl_calls += 1
            raise _make_status_error(
                429,
                "rate limit",
                body={"error": {"code": "rate_limit_exceeded", "type": "rate_limit"}},
                cls=openai.RateLimitError,
            )

        trace2 = RunTrace()
        client2 = _TracingLLMClient(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_rl))),
            trace2,
            deadline=time.monotonic() + 60.0,
            provider="disputa",
            max_retries=1,
        )
        with patch.object(trace2.stop_event, "wait", return_value=False):
            with self.assertRaises(RunStopped) as ctx2:
                client2.chat.completions.create(model="qwen/qwen4-35b-a3b", messages=[])
        self.assertEqual(rl_calls, 2)
        self.assertEqual(ctx2.exception.stop_reason, "api_transient")

    def test_llm_wrapper_disputa_provider_does_not_inject_openrouter_extra_body(self) -> None:
        captured: list[dict] = []

        def fake_create(**kwargs):
            captured.append(dict(kwargs))
            return _make_llm_response()

        raw_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        trace = RunTrace()

        disputa = _TracingLLMClient(
            raw_client,
            trace,
            deadline=time.monotonic() + 30.0,
            provider="disputa",
            pinned_provider="deepinfra",
        )
        disputa.chat.completions.create(model="gpt-6-luna", messages=[])
        self.assertNotIn("extra_body", captured[-1])

        disputa.chat.completions.create(
            model="gpt-6-luna",
            messages=[],
            extra_body={"custom": 1},
        )
        self.assertEqual(captured[-1]["extra_body"], {"custom": 1})

        openrouter_plain = _TracingLLMClient(
            raw_client,
            trace,
            deadline=time.monotonic() + 30.0,
            provider="openrouter",
        )
        openrouter_plain.chat.completions.create(
            model="qwen/qwen4-35b-a3b",
            messages=[],
            extra_body={"custom": 2},
        )
        self.assertEqual(
            captured[-1]["extra_body"],
            {"custom": 2, "usage": {"include": True}},
        )

        openrouter_pinned = _TracingLLMClient(
            raw_client,
            trace,
            deadline=time.monotonic() + 30.0,
            provider="OpenRouter",
            pinned_provider="deepinfra",
        )
        openrouter_pinned.chat.completions.create(
            model="qwen/qwen4-35b-a3b",
            messages=[],
            extra_body={"custom": 3},
        )
        self.assertEqual(
            captured[-1]["extra_body"],
            {"custom": 3, "usage": {"include": True}, "provider": {"only": ["deepinfra"]}},
        )

    def test_embedder_sets_abort_on_embedding_failed_and_run_timeout_and_sanitizes_exception(self) -> None:
        # 1. Сбой эмбеддинга: санитизация + set_abort в RunTrace
        secret = "emb_secret_token_98765"
        raw_fail = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=lambda **_kwargs: (_ for _ in ()).throw(
                    _make_status_error(400, f"bad input with {secret}")
                )
            )
        )
        trace1 = RunTrace()
        emb1 = _TracingOpenAIEmbedder(
            raw_fail,
            "text-embedding-3-small",
            trace1,
            deadline=time.monotonic() + 30.0,
            extra_secrets=(secret,),
        )
        with self.assertRaises(RunStopped) as ctx1:
            emb1.embed(["hello"])
        self.assertEqual(ctx1.exception.status, "error")
        self.assertEqual(ctx1.exception.stop_reason, "embedding_failed")
        self.assertEqual(ctx1.exception.error["status_code"], 400)
        self.assertNotIn(secret, ctx1.exception.error["message"])
        self.assertNotIn(secret, trace1.embedding_calls[0]["error"]["message"])
        self.assertTrue(trace1.stop_event.is_set())
        with self.assertRaises(RunStopped) as aborted1:
            trace1.raise_if_aborted()
        self.assertIs(aborted1.exception, ctx1.exception)

        # 2. Истёкший дедлайн: run_timeout + set_abort в RunTrace
        trace2 = RunTrace()
        emb2 = _TracingOpenAIEmbedder(
            raw_fail,
            "text-embedding-3-small",
            trace2,
            deadline=time.monotonic() - 1.0,
        )
        with self.assertRaises(RunStopped) as ctx2:
            emb2.embed(["hello"])
        self.assertEqual(ctx2.exception.status, "limit_reached")
        self.assertEqual(ctx2.exception.stop_reason, "run_timeout")
        self.assertTrue(trace2.stop_event.is_set())
        with self.assertRaises(RunStopped) as aborted2:
            trace2.raise_if_aborted()
        self.assertIs(aborted2.exception, ctx2.exception)

        # 3. Успешный вызов
        raw_ok = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=lambda **_kwargs: _make_emb_response([[0.1, 0.2], [0.3, 0.4]], prompt_tokens=15, total_tokens=15, cost=0.0001)
            )
        )
        trace3 = RunTrace()
        emb3 = _TracingOpenAIEmbedder(
            raw_ok,
            "text-embedding-3-small",
            trace3,
            deadline=time.monotonic() + 30.0,
        )
        vectors = emb3.embed(["a", "b"])
        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(len(trace3.embedding_calls), 1)
        rec = trace3.embedding_calls[0]
        self.assertEqual(rec["seq"], 1)
        self.assertEqual(rec["attempt"], 1)
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(rec["texts_count"], 2)
        self.assertEqual(rec["input_tokens"], 15)
        self.assertFalse(rec["usage_missing"])
        self.assertEqual(rec["provider_cost_usd"], 0.0001)
        self.assertIsNone(rec["error"])

    def test_run_trace_thread_safe_seq_and_abort_precedence(self) -> None:
        trace = RunTrace()
        llm_seqs: list[int] = []
        emb_seqs: list[int] = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            for _ in range(25):
                ls = trace.next_llm_seq()
                trace.record_llm_call({"seq": ls, "attempt": 1})
                es = trace.next_emb_seq()
                trace.record_embedding_call({"seq": es, "attempt": 1})
                with lock:
                    llm_seqs.append(ls)
                    emb_seqs.append(es)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(sorted(llm_seqs), list(range(1, 201)))
        self.assertEqual(sorted(emb_seqs), list(range(1, 201)))
        self.assertEqual(len(trace.llm_calls), 200)
        self.assertEqual(len(trace.embedding_calls), 200)
        self.assertEqual(trace.llm_logical_calls(), 200)

        # Приоритет: FatalAuthBillingError > RunStopped
        rs = RunStopped("error", "embedding_failed", {"type": "E", "status_code": 500, "message": "e"})
        fatal = FatalAuthBillingError({"type": "F", "status_code": 401, "message": "unauth"})
        trace.set_abort(rs)
        self.assertTrue(trace.stop_event.is_set())
        with self.assertRaises(RunStopped):
            trace.raise_if_aborted()

        trace.set_abort(fatal)
        with self.assertRaises(FatalAuthBillingError):
            trace.raise_if_aborted()

        trace.set_abort(rs)
        with self.assertRaises(FatalAuthBillingError):
            trace.raise_if_aborted()

    def test_deadline_sqlite_provider_preserves_ro_and_interrupts_on_stop_event(self) -> None:
        heavy_sql = """
        WITH RECURSIVE cnt(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM cnt WHERE x < 50000000
        )
        SELECT COUNT(*) FROM cnt
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            setup = sqlite3.connect(db_path)
            setup.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
            setup.execute("INSERT INTO items (id) VALUES (1)")
            setup.commit()
            setup.close()

            trace = RunTrace()
            provider = DeadlineSQLiteProvider(
                db_path,
                trace,
                run_deadline=time.monotonic() + 30.0,
                sql_query_timeout_s=10.0,
            )
            try:
                conn = provider.get_connection()
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM items").fetchone()[0], 1)

                # Режим mode=ro сохраняется: запись должна упасть
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("INSERT INTO items (id) VALUES (2)")

                # Прерывание через stop_event
                timer = threading.Timer(0.05, trace.stop_event.set)
                timer.start()
                try:
                    t0 = time.monotonic()
                    with self.assertRaises(sqlite3.OperationalError) as ctx:
                        conn.execute(heavy_sql).fetchall()
                    self.assertIn("interrupt", str(ctx.exception).lower())
                    self.assertLess(time.monotonic() - t0, 5.0)
                finally:
                    timer.cancel()
            finally:
                provider.close_all()

            # Прерывание по sql_query_timeout_s
            trace2 = RunTrace()
            provider2 = DeadlineSQLiteProvider(
                db_path,
                trace2,
                run_deadline=time.monotonic() + 30.0,
                sql_query_timeout_s=0.05,
            )
            try:
                conn2 = provider2.get_connection()
                t0 = time.monotonic()
                with self.assertRaises(sqlite3.OperationalError) as ctx2:
                    conn2.execute(heavy_sql).fetchall()
                self.assertIn("interrupt", str(ctx2.exception).lower())
                self.assertLess(time.monotonic() - t0, 5.0)
            finally:
                provider2.close_all()

    def test_llm_wrapper_omit_temperature_removes_temperature_kwarg(self) -> None:
        captured: list[dict[str, object]] = []

        def fake_create(**kwargs):
            captured.append(dict(kwargs))
            return _make_llm_response(content="ok", prompt_tokens=10, completion_tokens=5)

        raw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        trace = RunTrace()
        client = _TracingLLMClient(
            raw,
            trace,
            deadline=time.monotonic() + 30.0,
            provider="disputa",
            omit_temperature=True,
        )
        client.chat.completions.create(
            model="claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.7,
        )
        self.assertEqual(len(captured), 1)
        self.assertNotIn("temperature", captured[0])


if __name__ == "__main__":
    unittest.main()
