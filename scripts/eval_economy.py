"""
Раннер прогонов Чекпоинта 3 «Экономика LLM-пайплайна».

Запускает неизменённый agents.baseline_memory.agent.DataAnalystAgent на наборе
задач S01–S14, подключает внешние трейс-обёртки из scripts/tracing.py и пишет
самодостаточный сырой JSONL-журнал (схема §5 docs/TRACING_APPROACH.md).
"""

import argparse
import json
import re
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import openai  # noqa: E402

import config  # noqa: E402
from agents.baseline_memory.agent import DataAnalystAgent  # noqa: E402
from agents.baseline_memory.config import (  # noqa: E402
    LANCEDB_PATH,
    LANCEDB_TABLE_NAME,
    MAX_TOKENS,
    SQLITE_DB_PATH,
    TEMPERATURE,
)
from scripts.tracing import (  # noqa: E402
    DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S,
    DEFAULT_LLM_ATTEMPT_TIMEOUT_S,
    DEFAULT_MAX_LLM_CALLS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_RUN_SECONDS,
    DEFAULT_SQL_QUERY_TIMEOUT_S,
    DeadlineSQLiteProvider,
    FatalAuthBillingError,
    RunStopped,
    RunTrace,
    _TracingLLMClient,
    _TracingOpenAIEmbedder,
    sanitize_error,
)
from vector_db_tools.embeddings import HashingEmbedder  # noqa: E402
from vector_db_tools.lancedb.hybrid_search import HybridSearch  # noqa: E402

HARNESS_NAME = "baseline_memory"
DEFAULT_SEARCH_LIMITS = 60
DEFAULT_CASES_PATH = PROJECT_ROOT / "evals" / "context" / "search_tables_cases.jsonl"
DEFAULT_OUTPUT_PATH = "evals/economy/runs.jsonl"
OUTAGE_BREAKER_THRESHOLD = 3
TRANSIENT_STOP_REASONS = frozenset({"api_transient", "embedding_failed"})
_SLUG_INVALID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RESUME_KEY_FIELDS = ("harness", "provider", "configured_model", "case_id", "repeat_idx")


def load_cases(path: Path, case_ids: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """Загружает задачи из JSONL, исключая subtype == 'empty_query' (S15)."""
    wanted = set(case_ids) if case_ids is not None else None
    cases: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if item.get("subtype") == "empty_query":
                continue
            if wanted is not None and item.get("id") not in wanted:
                continue
            cases.append(item)
    return cases


def make_run_id(
    ts_utc: datetime,
    provider: str,
    model: str,
    case_id: str,
    repeat_idx: int,
) -> str:
    """Формирует уникальный идентификатор запуска по шаблону §5."""
    if ts_utc.tzinfo is not None:
        ts_utc = ts_utc.astimezone(timezone.utc)
    ts_str = ts_utc.strftime("%Y%m%dT%H%M%SZ")
    provider_slug = _SLUG_INVALID_RE.sub("_", provider).strip("_")
    model_slug = _SLUG_INVALID_RE.sub("_", model).strip("_")
    return f"{ts_str}_{provider_slug}_{model_slug}_{case_id}_r{repeat_idx}"


def preflight_check(
    db_path: Path,
    lancedb_path: Path,
    table_name: str,
    embed_client: Any,
    embed_model: str,
    timeout_s: float = DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S,
    *,
    extra_secrets: Sequence[str] = (),
) -> int:
    """Проверяет наличие SQLite/LanceDB и совпадение размерности индекса с эмбеддером."""
    db_path = Path(db_path)
    lancedb_path = Path(lancedb_path)

    if not db_path.exists():
        print(f"Preflight failed: SQLite DB not found: {db_path}", file=sys.stderr)
        raise SystemExit(1)
    if not lancedb_path.exists():
        print(f"Preflight failed: LanceDB path not found: {lancedb_path}", file=sys.stderr)
        raise SystemExit(1)

    try:
        import lancedb

        table = lancedb.connect(str(lancedb_path)).open_table(table_name)
        vectors = table.head(1).to_pydict().get("vector") or []
    except Exception as exc:
        err = sanitize_error(exc, extra_secrets)
        print(
            f"Preflight failed: cannot read LanceDB table '{table_name}': {json.dumps(err, ensure_ascii=False)}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not vectors or not vectors[0]:
        print(
            f"Preflight failed: LanceDB table '{table_name}' contains no vectors",
            file=sys.stderr,
        )
        raise SystemExit(1)
    index_dim = len(vectors[0])

    if not embed_model:
        expected_dim = HashingEmbedder().dim
    else:
        if embed_client is None:
            print(
                "Preflight failed: embedding client is required when EMBEDDING_MODEL is set",
                file=sys.stderr,
            )
            raise SystemExit(1)
        try:
            resp = embed_client.embeddings.create(
                model=embed_model,
                input=["ping"],
                timeout=timeout_s,
            )
        except Exception as exc:
            err = sanitize_error(exc, extra_secrets)
            print(
                f"Preflight failed: embedding ping error: {json.dumps(err, ensure_ascii=False)}",
                file=sys.stderr,
            )
            raise SystemExit(1)

        top_err = (getattr(resp, "model_extra", None) or {}).get("error")
        if top_err:
            err = sanitize_error(RuntimeError(str(top_err)), extra_secrets)
            print(
                f"Preflight failed: embedding ping returned error: {json.dumps(err, ensure_ascii=False)}",
                file=sys.stderr,
            )
            raise SystemExit(1)

        data = getattr(resp, "data", None)
        if not data or not getattr(data[0], "embedding", None):
            print("Preflight failed: embedding ping returned empty data", file=sys.stderr)
            raise SystemExit(1)
        expected_dim = len(data[0].embedding)

    if index_dim != expected_dim:
        embedder_label = embed_model or "HashingEmbedder"
        print(
            f"Preflight failed: LanceDB index dim ({index_dim}) != "
            f"{embedder_label} dim ({expected_dim}). "
            "Rebuild index with scripts/prepare_company_data.py.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    return index_dim


def _extract_tool_names(agent: Any, output: Any) -> list[str]:
    """Собирает имена выполненных инструментов из output.history или agent._messages."""
    if output is not None:
        return [
            item.tool_name
            for item in getattr(output, "history", [])
            if getattr(item, "role", None) == "tool" and getattr(item, "tool_name", None)
        ]
    return [
        msg["tool_name"]
        for msg in getattr(agent, "_messages", [])
        if msg.get("role") == "tool" and msg.get("tool_name")
    ]


def _project_sql_queries(agent: Any) -> list[dict[str, Any]]:
    """Оставляет только поля query, success и result_count из истории SQL-инструмента."""
    return [
        {
            "query": row["query"],
            "success": row["success"],
            "result_count": row["result_count"],
        }
        for row in agent.sql_tool.history.get_queries()
    ]


def _format_spent_tokens(trace: RunTrace) -> str:
    """Формирует краткую сводку уже потраченных токенов для stderr при фатальном сбое."""
    llm_in = sum(c.get("input_tokens", 0) for c in trace.llm_calls)
    llm_cached = sum(c.get("cached_input_tokens", 0) for c in trace.llm_calls)
    llm_out = sum(c.get("output_tokens", 0) for c in trace.llm_calls)
    llm_reasoning = sum(c.get("reasoning_output_tokens", 0) for c in trace.llm_calls)
    emb_in = sum(c.get("input_tokens", 0) for c in trace.embedding_calls)
    return (
        f"llm_calls={len(trace.llm_calls)} "
        f"(in={llm_in}, cached={llm_cached}, out={llm_out}, reasoning={llm_reasoning}), "
        f"embedding_calls={len(trace.embedding_calls)} (in={emb_in})"
    )


def run_single_case(
    case: dict[str, Any],
    *,
    repeat_idx: int,
    provider: str,
    model: str,
    shared_llm_client: Any,
    shared_emb_client: Any = None,
    embed_model: Optional[str] = None,
    pinned_provider: Optional[str] = None,
    db_path: Path | str = SQLITE_DB_PATH,
    lancedb_path: Path | str = LANCEDB_PATH,
    table_name: str = LANCEDB_TABLE_NAME,
    search_limits: int = DEFAULT_SEARCH_LIMITS,
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
    max_run_seconds: float = DEFAULT_MAX_RUN_SECONDS,
    llm_attempt_timeout_s: float = DEFAULT_LLM_ATTEMPT_TIMEOUT_S,
    embedding_attempt_timeout_s: float = DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S,
    sql_query_timeout_s: float = DEFAULT_SQL_QUERY_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    extra_secrets: Sequence[str] = (),
    trace: Optional[RunTrace] = None,
) -> dict[str, Any]:
    """Выполняет один кейс на свежем DataAnalystAgent и возвращает запись схемы §5."""
    active_embed_model = config.EMBEDDING_MODEL if embed_model is None else embed_model
    active_base_url = config.BASE_URL if base_url is None else base_url
    active_api_key = config.API_KEY if api_key is None else api_key
    secrets = tuple(s for s in (active_base_url, active_api_key, *extra_secrets) if s)

    run_trace = trace if trace is not None else RunTrace()
    ts_utc = datetime.now(timezone.utc)
    prompt_date = datetime.now().strftime("%d.%m.%Y")
    deadline = time.monotonic() + max_run_seconds

    agent = DataAnalystAgent(
        base_url=active_base_url,
        api_key=active_api_key,
        model=model,
        search_limits=search_limits,
    )

    output: Any = None
    status = "completed"
    stop_reason: Optional[str] = None
    error: Optional[dict[str, Any]] = None
    t_start = time.perf_counter()

    with ExitStack() as stack:
        stack.callback(agent.sql_tool.close)
        stack.callback(setattr, agent.search_tool, "_searcher", None)

        # Закрываем неиспользуемый клиент, созданный внутри DataAnalystAgent.__init__
        unused_client = getattr(agent, "client", None)
        close_unused = getattr(unused_client, "close", None)
        if unused_client is not shared_llm_client and callable(close_unused):
            close_unused()

        omit_temperature = model in {"claude-sonnet-5-5", "claude-haiku-5-5"}
        agent.client = _TracingLLMClient(
            shared_llm_client,
            run_trace,
            deadline=deadline,
            provider=provider,
            max_llm_calls=max_llm_calls,
            attempt_timeout_s=llm_attempt_timeout_s,
            max_retries=max_retries,
            extra_secrets=secrets,
            pinned_provider=pinned_provider,
            omit_temperature=omit_temperature,
        )
        agent.sql_tool._provider = DeadlineSQLiteProvider(
            str(db_path),
            run_trace,
            deadline,
            sql_query_timeout_s=sql_query_timeout_s,
        )

        try:
            if active_embed_model:
                case_embedder = _TracingOpenAIEmbedder(
                    shared_emb_client,
                    active_embed_model,
                    run_trace,
                    deadline=deadline,
                    attempt_timeout_s=embedding_attempt_timeout_s,
                    max_retries=max_retries,
                    extra_secrets=secrets,
                )
                agent.search_tool._searcher = HybridSearch(
                    str(lancedb_path),
                    table_name,
                    embedder=case_embedder,
                )
            else:
                # Инициализируем HashingEmbedder на главном потоке до параллельных tool calls
                agent.search_tool._get_searcher()

            output = agent.run(case["question"])
        except FatalAuthBillingError:
            raise
        except RunStopped as exc:
            try:
                run_trace.raise_if_aborted()
            except FatalAuthBillingError:
                raise
            except RunStopped:
                pass
            status = exc.status
            stop_reason = exc.stop_reason
            error = exc.error
        except Exception as exc:
            try:
                run_trace.raise_if_aborted()
            except FatalAuthBillingError:
                raise
            except RunStopped as aborted:
                status = aborted.status
                stop_reason = aborted.stop_reason
                error = aborted.error
            else:
                status = "error"
                stop_reason = "agent_runtime"
                error = sanitize_error(exc, secrets)
        else:
            # На нормальном возврате deadline не проверяем, чтобы не потерять готовый ответ
            try:
                run_trace.raise_if_aborted()
            except FatalAuthBillingError:
                raise
            except RunStopped as aborted:
                status = aborted.status
                stop_reason = aborted.stop_reason
                error = aborted.error
            else:
                if agent.get_tool_call_count() >= agent.search_limits:
                    status = "limit_reached"
                    stop_reason = "search_limits"
                    error = None
                else:
                    status = "completed"
                    stop_reason = None
                    error = None

        wall_clock_s = time.perf_counter() - t_start
        execution = {
            "tool_calls_count": agent.get_tool_call_count(),
            "tool_names": _extract_tool_names(agent, output),
            "sql_queries": _project_sql_queries(agent),
            "answer": output.message if (status == "completed" and output is not None) else "",
        }

    return {
        "run_id": make_run_id(ts_utc, provider, model, case["id"], repeat_idx),
        "timestamp_utc": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "case_id": case["id"],
        "category": case.get("category"),
        "subtype": case.get("subtype"),
        "repeat_idx": repeat_idx,
        "harness": HARNESS_NAME,
        "provider": provider,
        "configured_model": model,
        "embedder": active_embed_model or "hashing",
        "config": {
            "temperature": None if omit_temperature else TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "search_limits": search_limits,
            "max_llm_calls": max_llm_calls,
            "max_run_seconds": max_run_seconds,
            "pinned_provider": pinned_provider,
            "prompt_date": prompt_date,
        },
        "status": status,
        "stop_reason": stop_reason,
        "error": error,
        "wall_clock_s": wall_clock_s,
        "execution": execution,
        "llm_calls": list(run_trace.llm_calls),
        "embedding_calls": list(run_trace.embedding_calls),
    }


def _resume_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Строит ключ дедупликации (harness, provider, configured_model, case_id, repeat_idx)."""
    return tuple(record[field] for field in _RESUME_KEY_FIELDS)


def _load_done_keys(output_path: Path, *, retry_transient: bool) -> set[tuple[Any, ...]]:
    """Читает существующий JSONL для --resume и проверяет целостность каждой строки."""
    latest_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    if not output_path.exists():
        return set()

    with output_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                print(
                    f"Corrupt JSONL line {line_no} in {output_path}: {exc.msg}",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            if not isinstance(rec, dict) or any(field not in rec for field in _RESUME_KEY_FIELDS):
                print(
                    f"Corrupt JSONL line {line_no} in {output_path}: missing required resume key fields",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            latest_by_key[_resume_key(rec)] = rec

    if not retry_transient:
        return set(latest_by_key.keys())
    return {
        key
        for key, rec in latest_by_key.items()
        if rec.get("stop_reason") not in TRANSIENT_STOP_REASONS
    }


def _build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Run baseline_memory economy benchmark and write raw runs.jsonl."
    )
    parser.add_argument("--models", nargs="+", required=True, help="List of model IDs to evaluate.")
    parser.add_argument("--provider", default="disputa", help="Logical provider label.")
    parser.add_argument(
        "--pin-provider",
        default=None,
        help="Optional upstream provider pinning for OpenRouter extra_body.",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Number of repeats per case.")
    parser.add_argument("--cases", nargs="+", default=None, help="Optional subset of case IDs.")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSONL path (default: evals/economy/runs.jsonl).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--resume", action="store_true", help="Resume from existing JSONL.")
    mode_group.add_argument("--overwrite", action="store_true", help="Overwrite existing JSONL.")
    parser.add_argument(
        "--retry-transient",
        action="store_true",
        help="With --resume, rerun keys whose latest stop_reason is api_transient or embedding_failed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Точка входа CLI для прогона бенчмарка экономики."""
    args = _build_parser().parse_args(argv)
    if args.repeats < 1:
        print("--repeats must be >= 1", file=sys.stderr)
        raise SystemExit(1)

    output_path = Path(args.output)
    if output_path.exists() and output_path.stat().st_size > 0:
        if not args.resume and not args.overwrite:
            print(
                f"Output file already exists and is non-empty: {output_path}. "
                "Use --resume or --overwrite.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    cases = load_cases(DEFAULT_CASES_PATH, case_ids=args.cases)
    if args.cases is not None:
        loaded_ids = {c["id"] for c in cases}
        missing = [cid for cid in args.cases if cid not in loaded_ids]
        if missing:
            print(
                f"Unknown or excluded case IDs: {', '.join(missing)}",
                file=sys.stderr,
            )
            raise SystemExit(1)
    if not cases:
        print("No cases to run.", file=sys.stderr)
        raise SystemExit(1)

    done_keys = _load_done_keys(output_path, retry_transient=args.retry_transient) if args.resume else set()

    has_pending = any(
        (HARNESS_NAME, args.provider, model, case["id"], repeat_idx) not in done_keys
        for model in args.models
        for repeat_idx in range(1, args.repeats + 1)
        for case in cases
    )
    if not has_pending:
        return 0

    embed_model = config.EMBEDDING_MODEL
    with ExitStack() as stack:
        shared_emb_client: Any = None
        if embed_model:
            shared_emb_client = openai.Client(
                base_url=config.EMBEDDING_BASE_URL,
                api_key=config.EMBEDDING_API_KEY,
                max_retries=0,
            )
            stack.callback(shared_emb_client.close)

        preflight_check(
            Path(SQLITE_DB_PATH),
            Path(LANCEDB_PATH),
            LANCEDB_TABLE_NAME,
            shared_emb_client,
            embed_model,
            DEFAULT_EMBEDDING_ATTEMPT_TIMEOUT_S,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        file_mode = "a" if args.resume else "w"
        out_file = stack.enter_context(output_path.open(file_mode, encoding="utf-8"))

        consecutive_embedding_failed = 0
        stop_batch = False

        for model in args.models:
            if stop_batch:
                break

            model_pending = any(
                (HARNESS_NAME, args.provider, model, case["id"], repeat_idx) not in done_keys
                for repeat_idx in range(1, args.repeats + 1)
                for case in cases
            )
            if not model_pending:
                continue

            shared_llm_client = openai.Client(
                base_url=config.BASE_URL,
                api_key=config.API_KEY,
                max_retries=0,
            )
            consecutive_api_transient = 0
            stop_model = False

            try:
                # Внешний цикл — повторы, внутренний — кейсы (чтобы r2 не шёл вплотную за r1)
                for repeat_idx in range(1, args.repeats + 1):
                    if stop_model or stop_batch:
                        break
                    for case in cases:
                        key = (HARNESS_NAME, args.provider, model, case["id"], repeat_idx)
                        if key in done_keys:
                            continue

                        case_trace = RunTrace()
                        try:
                            record = run_single_case(
                                case,
                                repeat_idx=repeat_idx,
                                provider=args.provider,
                                model=model,
                                shared_llm_client=shared_llm_client,
                                shared_emb_client=shared_emb_client,
                                embed_model=embed_model,
                                pinned_provider=args.pin_provider,
                                trace=case_trace,
                            )
                        except FatalAuthBillingError as exc:
                            print(
                                f"Fatal auth/billing error on {model} {case['id']} r{repeat_idx}: "
                                f"{json.dumps(exc.error, ensure_ascii=False)} | "
                                f"spent: {_format_spent_tokens(case_trace)}",
                                file=sys.stderr,
                            )
                            raise SystemExit(1)

                        out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_file.flush()
                        done_keys.add(key)

                        stop_reason = record.get("stop_reason")
                        has_ok_llm = any(c.get("status") == "ok" for c in record.get("llm_calls", []))
                        if stop_reason == "api_transient" and not has_ok_llm:
                            consecutive_api_transient += 1
                        else:
                            consecutive_api_transient = 0

                        if stop_reason == "embedding_failed":
                            consecutive_embedding_failed += 1
                        else:
                            consecutive_embedding_failed = 0

                        if consecutive_embedding_failed >= OUTAGE_BREAKER_THRESHOLD:
                            print(
                                f"Outage breaker: {OUTAGE_BREAKER_THRESHOLD} consecutive "
                                "embedding_failed; stopping batch.",
                                file=sys.stderr,
                            )
                            stop_batch = True
                            break
                        if consecutive_api_transient >= OUTAGE_BREAKER_THRESHOLD:
                            print(
                                f"Outage breaker: {OUTAGE_BREAKER_THRESHOLD} consecutive "
                                f"seq-1 api_transient for model '{model}'; skipping remaining cases.",
                                file=sys.stderr,
                            )
                            stop_model = True
                            break
            finally:
                shared_llm_client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
