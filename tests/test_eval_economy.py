"""Unit-тесты для раннера прогонов экономики scripts/eval_economy.py."""

import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from agents.schema.output_schema import DataAnalystOutput, HistoryItem, TokenCounts  # noqa: E402
from scripts.eval_economy import (  # noqa: E402
    load_cases,
    main,
    make_run_id,
    preflight_check,
    run_single_case,
)
from scripts.tracing import (  # noqa: E402
    DeadlineSQLiteProvider,
    FatalAuthBillingError,
    RunStopped,
    _TracingLLMClient,
    _TracingOpenAIEmbedder,
)


def _make_fake_agent(
    *,
    run_fn,
    search_limits: int = 60,
    tool_call_count: int = 2,
    sql_queries: list[dict] | None = None,
    messages: list[dict] | None = None,
) -> MagicMock:
    """Создаёт минимальный мок DataAnalystAgent с нужными атрибутами."""
    agent = MagicMock()
    agent.search_limits = search_limits
    agent.client = MagicMock()
    agent.client.close = MagicMock()
    agent.sql_tool = MagicMock()
    agent.sql_tool._provider = None
    agent.sql_tool.close = MagicMock()
    agent.sql_tool.history = MagicMock()
    agent.sql_tool.history.get_queries.return_value = list(sql_queries or [])
    agent.search_tool = MagicMock()
    agent.search_tool._searcher = None
    agent.search_tool._get_searcher = MagicMock(return_value=MagicMock())
    agent._messages = list(messages or [])
    agent.get_tool_call_count.return_value = tool_call_count
    agent.run.side_effect = lambda query: run_fn(agent, query)
    return agent


def _make_output(
    message: str = "290 сотрудников (HumanResources_Employee)",
    history: list[HistoryItem] | None = None,
) -> DataAnalystOutput:
    """Строит минимальный DataAnalystOutput."""
    return DataAnalystOutput(
        message=message,
        history=history
        if history is not None
        else [
            HistoryItem(role="user", content="question"),
            HistoryItem(
                role="tool",
                content="",
                tool_name="search_tables",
                tool_args={"query": "сотрудники"},
                tool_result="found",
            ),
            HistoryItem(
                role="tool",
                content="",
                tool_name="execute_sql",
                tool_args={"query": "SELECT 1"},
                tool_result="1",
            ),
            HistoryItem(role="assistant", content=message),
        ],
        sources=[],
        token_counts=TokenCounts(input_tokens=100, output_tokens=20),
        latency=0.1,
    )


def _write_cases(path: Path, cases: list[dict]) -> None:
    """Записывает список кейсов в JSONL-файл."""
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in cases) + "\n",
        encoding="utf-8",
    )


def _make_record(
    *,
    case_id: str,
    repeat_idx: int = 1,
    model: str = "model-a",
    provider: str = "disputa",
    harness: str = "baseline_memory",
    status: str = "completed",
    stop_reason: str | None = None,
    llm_calls: list[dict] | None = None,
) -> dict:
    """Строит минимальную запись JSONL для тестов resume и outage breaker."""
    return {
        "run_id": f"20261227T120000Z_{provider}_{model}_{case_id}_r{repeat_idx}",
        "timestamp_utc": "2026-12-27T12:00:00Z",
        "case_id": case_id,
        "category": "typical",
        "subtype": None,
        "repeat_idx": repeat_idx,
        "harness": harness,
        "provider": provider,
        "configured_model": model,
        "embedder": "hashing",
        "config": {
            "temperature": 0.7,
            "max_tokens": 4096,
            "search_limits": 60,
            "max_llm_calls": 20,
            "max_run_seconds": 180.0,
            "pinned_provider": None,
            "prompt_date": "27.12.2026",
        },
        "status": status,
        "stop_reason": stop_reason,
        "error": None if stop_reason is None else {"type": "Err", "status_code": 503, "message": "x"},
        "wall_clock_s": 0.5,
        "execution": {
            "tool_calls_count": 0,
            "tool_names": [],
            "sql_queries": [],
            "answer": "ok" if status == "completed" else "",
        },
        "llm_calls": list(llm_calls or []),
        "embedding_calls": [],
    }


def _read_jsonl(path: Path) -> list[dict]:
    """Читает непустые строки JSONL-файла."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TestEvalEconomy(unittest.TestCase):
    def test_load_cases_excludes_s15_empty_query(self):
        cases_path = PROJECT_ROOT / "evals" / "context" / "search_tables_cases.jsonl"
        cases = load_cases(cases_path)

        self.assertEqual(len(cases), 14)
        self.assertNotIn("S15", [c["id"] for c in cases])
        self.assertTrue(all(c.get("subtype") != "empty_query" for c in cases))

        subset = load_cases(cases_path, case_ids=["S01", "S06", "S15"])
        self.assertEqual([c["id"] for c in subset], ["S01", "S06"])

    def test_make_run_id_format(self):
        ts = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
        run_id = make_run_id(ts, "openrouter", "qwen/qwen3-32b", "S01", 1)
        self.assertEqual(run_id, "20261227T120000Z_openrouter_qwen_qwen3-32b_S01_r1")

    def test_preflight_check_hashing_and_api_embedder_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "data.db"
            lancedb_path = tmp / "lancedb"
            db_path.write_bytes(b"")
            lancedb_path.mkdir()

            fake_table = MagicMock()
            fake_table.head.return_value.to_pydict.return_value = {"vector": [[0.1] * 256]}
            fake_conn = MagicMock()
            fake_conn.open_table.return_value = fake_table

            with patch("lancedb.connect", return_value=fake_conn):
                dim = preflight_check(db_path, lancedb_path, "table_descriptions", None, "", 30.0)
                self.assertEqual(dim, 256)

                fake_table.head.return_value.to_pydict.return_value = {"vector": [[0.1] * 128]}
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        preflight_check(db_path, lancedb_path, "table_descriptions", None, "", 30.0)
                self.assertEqual(ctx.exception.code, 1)

                fake_table.head.return_value.to_pydict.return_value = {"vector": [[0.1] * 1536]}
                embed_client = MagicMock()
                embed_client.embeddings.create.return_value = SimpleNamespace(
                    data=[SimpleNamespace(embedding=[0.0] * 1536)],
                    model_extra={},
                )
                dim_api = preflight_check(
                    db_path,
                    lancedb_path,
                    "table_descriptions",
                    embed_client,
                    "text-embedding-3-small",
                    15.0,
                )
                self.assertEqual(dim_api, 1536)
                embed_client.embeddings.create.assert_called_once_with(
                    model="text-embedding-3-small",
                    input=["ping"],
                    timeout=15.0,
                )

                embed_client.embeddings.create.side_effect = RuntimeError(
                    "boom sk-secret-123 https://proxy.example.com/v1"
                )
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    with self.assertRaises(SystemExit) as ctx:
                        preflight_check(
                            db_path,
                            lancedb_path,
                            "table_descriptions",
                            embed_client,
                            "text-embedding-3-small",
                            15.0,
                        )
                self.assertEqual(ctx.exception.code, 1)
                self.assertNotIn("sk-secret-123", err_buf.getvalue())
                self.assertNotIn("proxy.example.com", err_buf.getvalue())

            # Отсутствующая БД
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    preflight_check(tmp / "missing.db", lancedb_path, "table_descriptions", None, "", 30.0)
            self.assertEqual(ctx.exception.code, 1)

    def test_run_single_case_preserves_completed_answer_even_if_clock_passed_deadline(self):
        case = {"id": "S01", "category": "typical", "question": "Сколько сотрудников?"}
        fake_agent = _make_fake_agent(
            run_fn=lambda agent, q: (
                time.sleep(0.02),
                _make_output("В компании 290 сотрудников."),
            )[1],
            tool_call_count=2,
            sql_queries=[
                {
                    "query": "SELECT COUNT(*) FROM HumanResources_Employee",
                    "tables": ["HumanResources_Employee"],
                    "success": True,
                    "result_count": 1,
                }
            ],
        )

        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent):
            record = run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="qwen/qwen4-35b-a3b",
                shared_llm_client=MagicMock(),
                embed_model="",
                max_run_seconds=0.001,
            )

        self.assertEqual(record["status"], "completed")
        self.assertIsNone(record["stop_reason"])
        self.assertIsNone(record["error"])
        self.assertEqual(record["execution"]["answer"], "В компании 290 сотрудников.")
        self.assertEqual(record["embedder"], "hashing")
        self.assertEqual(record["execution"]["tool_names"], ["search_tables", "execute_sql"])
        self.assertEqual(record["execution"]["tool_calls_count"], 2)

    def test_run_single_case_raises_trace_abort_before_search_limits(self):
        case = {"id": "S02", "category": "typical", "question": "Какая выручка?"}

        def run_with_swallowed_emb_error(agent, _q):
            agent.client._trace.set_abort(
                RunStopped(
                    "error",
                    "embedding_failed",
                    {"type": "APIConnectionError", "status_code": None, "message": "down"},
                )
            )
            return _make_output("Достигнут лимит вызовов инструментов.")

        fake_agent = _make_fake_agent(
            run_fn=run_with_swallowed_emb_error,
            search_limits=5,
            tool_call_count=5,
        )

        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent):
            record = run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                embed_model="",
                search_limits=5,
            )

        self.assertEqual(record["status"], "error")
        self.assertEqual(record["stop_reason"], "embedding_failed")
        self.assertEqual(record["execution"]["answer"], "")

    def test_run_single_case_projects_sql_queries_to_three_keys_and_sets_empty_answer_on_limit(self):
        case = {"id": "S06", "category": "complex", "question": "Кто выполнил квоту?"}
        fake_agent = _make_fake_agent(
            run_fn=lambda agent, q: _make_output(
                "Достигнут лимит вызовов инструментов. Ответ может быть неполным."
            ),
            search_limits=60,
            tool_call_count=60,
            sql_queries=[
                {
                    "query": "SELECT * FROM Sales_SalesPersonQuotaHistory LIMIT 5",
                    "tables": ["Sales_SalesPersonQuotaHistory"],
                    "success": True,
                    "result_count": 5,
                }
            ],
        )

        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent):
            record = run_single_case(
                case,
                repeat_idx=2,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                embed_model="",
                search_limits=60,
            )

        self.assertEqual(record["status"], "limit_reached")
        self.assertEqual(record["stop_reason"], "search_limits")
        self.assertIsNone(record["error"])
        self.assertEqual(record["execution"]["answer"], "")
        self.assertEqual(
            record["execution"]["sql_queries"],
            [
                {
                    "query": "SELECT * FROM Sales_SalesPersonQuotaHistory LIMIT 5",
                    "success": True,
                    "result_count": 5,
                }
            ],
        )
        self.assertEqual(
            set(record["execution"]["sql_queries"][0].keys()),
            {"query", "success", "result_count"},
        )

    def test_run_single_case_rechecks_fatal_auth_inside_agent_exception_handler(self):
        case = {"id": "S03", "category": "typical", "question": "Поставщики?"}
        fatal = FatalAuthBillingError(
            {"type": "AuthenticationError", "status_code": 401, "message": "bad key"}
        )

        def run_raises_runtime(agent, _q):
            agent.client._trace.set_abort(fatal)
            raise RuntimeError("TypeError inside agent loop")

        fake_agent = _make_fake_agent(run_fn=run_raises_runtime)
        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent):
            with self.assertRaises(FatalAuthBillingError) as ctx:
                run_single_case(
                    case,
                    repeat_idx=1,
                    provider="disputa",
                    model="model-a",
                    shared_llm_client=MagicMock(),
                    embed_model="",
                )
        self.assertIs(ctx.exception, fatal)

        # Также проверяем случай RunStopped + сохранённый FatalAuthBillingError
        def run_raises_run_stopped(agent, _q):
            agent.client._trace.set_abort(fatal)
            raise RunStopped("limit_reached", "max_llm_calls")

        fake_agent_2 = _make_fake_agent(run_fn=run_raises_run_stopped)
        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent_2):
            with self.assertRaises(FatalAuthBillingError) as ctx2:
                run_single_case(
                    case,
                    repeat_idx=1,
                    provider="disputa",
                    model="model-a",
                    shared_llm_client=MagicMock(),
                    embed_model="",
                )
        self.assertIs(ctx2.exception, fatal)

    def test_run_single_case_surfaces_embedding_failed_and_falls_back_to_agent_runtime(self):
        case = {"id": "S04", "category": "typical", "question": "Остатки?"}

        def run_generic_with_emb_abort(agent, _q):
            agent.client._trace.set_abort(
                RunStopped(
                    "error",
                    "embedding_failed",
                    {"type": "APITimeoutError", "status_code": None, "message": "timeout"},
                )
            )
            raise ValueError("downstream failure")

        fake_agent = _make_fake_agent(
            run_fn=run_generic_with_emb_abort,
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "tool", "tool_name": "search_tables", "content": "err"},
                {"role": "tool", "tool_name": "execute_sql", "content": "1"},
            ],
        )
        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent):
            record = run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                embed_model="",
            )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["stop_reason"], "embedding_failed")
        self.assertEqual(record["execution"]["tool_names"], ["search_tables", "execute_sql"])
        self.assertEqual(record["execution"]["answer"], "")

        fake_agent_rt = _make_fake_agent(
            run_fn=lambda agent, q: (_ for _ in ()).throw(
                TypeError("broken args sk-abc-999")
            ),
            messages=[{"role": "tool", "tool_name": "execute_sql", "content": ""}],
        )
        with patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent_rt):
            record_rt = run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                embed_model="",
            )
        self.assertEqual(record_rt["status"], "error")
        self.assertEqual(record_rt["stop_reason"], "agent_runtime")
        self.assertEqual(record_rt["error"]["type"], "TypeError")
        self.assertNotIn("sk-abc-999", record_rt["error"]["message"])
        self.assertEqual(record_rt["execution"]["tool_names"], ["execute_sql"])

    def test_run_single_case_hooks_resources_and_cleans_up(self):
        case = {"id": "S01", "category": "typical", "question": "Сколько?"}
        unused_client = MagicMock()
        observed: dict[str, object] = {}

        def run_inspect(agent, _q):
            observed["client_type"] = type(agent.client)
            observed["provider_type"] = type(agent.sql_tool._provider)
            observed["searcher"] = agent.search_tool._searcher
            return _make_output("ok")

        fake_agent = _make_fake_agent(run_fn=run_inspect)
        fake_agent.client = unused_client
        fake_searcher = MagicMock()

        with (
            patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent),
            patch("scripts.eval_economy.HybridSearch", return_value=fake_searcher) as hs_cls,
        ):
            record = run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                shared_emb_client=MagicMock(),
                embed_model="text-embedding-3-small",
                db_path=Path("/tmp/fake.db"),
                lancedb_path=Path("/tmp/fake_lance"),
                table_name="table_descriptions",
            )

        self.assertEqual(record["embedder"], "text-embedding-3-small")
        self.assertIs(observed["client_type"], _TracingLLMClient)
        self.assertIs(observed["provider_type"], DeadlineSQLiteProvider)
        self.assertIs(observed["searcher"], fake_searcher)
        self.assertIsInstance(hs_cls.call_args.kwargs["embedder"], _TracingOpenAIEmbedder)
        unused_client.close.assert_called_once()
        fake_agent.sql_tool.close.assert_called_once()
        self.assertIsNone(fake_agent.search_tool._searcher)
        fake_agent.search_tool._get_searcher.assert_not_called()

        # При HashingEmbedder _get_searcher вызывается на главном потоке
        fake_agent_hash = _make_fake_agent(run_fn=lambda agent, q: _make_output("ok"))
        with (
            patch("scripts.eval_economy.DataAnalystAgent", return_value=fake_agent_hash),
            patch("scripts.eval_economy.HybridSearch") as hs_cls_hash,
        ):
            run_single_case(
                case,
                repeat_idx=1,
                provider="disputa",
                model="model-a",
                shared_llm_client=MagicMock(),
                embed_model="",
            )
        hs_cls_hash.assert_not_called()
        fake_agent_hash.search_tool._get_searcher.assert_called_once()
        fake_agent_hash.sql_tool.close.assert_called_once()
        self.assertIsNone(fake_agent_hash.search_tool._searcher)

    def test_resume_fails_on_existing_file_without_flag_and_on_corrupt_line(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(cases_path, [{"id": "S01", "category": "typical", "question": "q1"}])
            output_path.write_text(json.dumps(_make_record(case_id="S01")) + "\n", encoding="utf-8")

            with (
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256) as pf,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    main(
                        [
                            "--models",
                            "model-a",
                            "--cases",
                            "S01",
                            "--output",
                            str(output_path),
                        ]
                    )
            self.assertEqual(ctx.exception.code, 1)
            pf.assert_not_called()

            # Битая строка JSONL при --resume
            output_path.write_text(
                json.dumps(_make_record(case_id="S01")) + "\n{not-json\n",
                encoding="utf-8",
            )
            err_buf = io.StringIO()
            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256) as pf2,
                contextlib.redirect_stderr(err_buf),
            ):
                with self.assertRaises(SystemExit) as ctx2:
                    main(
                        [
                            "--models",
                            "model-a",
                            "--output",
                            str(output_path),
                            "--resume",
                        ]
                    )
            self.assertEqual(ctx2.exception.code, 1)
            self.assertIn("2", err_buf.getvalue())
            pf2.assert_not_called()

    def test_resume_skips_done_keys_and_retry_transient_reruns_outage_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(
                cases_path,
                [
                    {"id": "S01", "category": "typical", "question": "q1"},
                    {"id": "S02", "category": "typical", "question": "q2"},
                    {"id": "S03", "category": "typical", "question": "q3"},
                    {"id": "S04", "category": "typical", "question": "q4"},
                ],
            )
            existing = [
                _make_record(case_id="S01", status="completed", stop_reason=None),
                _make_record(case_id="S02", status="error", stop_reason="api_transient"),
                _make_record(case_id="S03", status="error", stop_reason="embedding_failed"),
                # Сначала был api_transient, потом completed — повторно запускать не должен
                _make_record(case_id="S04", status="error", stop_reason="api_transient"),
                _make_record(case_id="S04", status="completed", stop_reason=None),
            ]
            output_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n",
                encoding="utf-8",
            )

            called: list[tuple[str, int]] = []

            def fake_run(case, **kwargs):
                called.append((case["id"], kwargs["repeat_idx"]))
                return _make_record(
                    case_id=case["id"],
                    repeat_idx=kwargs["repeat_idx"],
                    model=kwargs["model"],
                )

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
            ):
                rc = main(
                    [
                        "--models",
                        "model-a",
                        "--repeats",
                        "1",
                        "--output",
                        str(output_path),
                        "--resume",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(called, [])

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
            ):
                rc2 = main(
                    [
                        "--models",
                        "model-a",
                        "--repeats",
                        "1",
                        "--output",
                        str(output_path),
                        "--resume",
                        "--retry-transient",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(called, [("S02", 1), ("S03", 1)])
            rows = _read_jsonl(output_path)
            self.assertEqual(len(rows), 7)

    def test_outage_breaker_breaks_current_model_after_three_seq1_api_transient(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(
                cases_path,
                [{"id": f"S0{i}", "category": "typical", "question": f"q{i}"} for i in range(1, 6)],
            )

            called: list[tuple[str, str]] = []

            def fake_run(case, **kwargs):
                model = kwargs["model"]
                called.append((model, case["id"]))
                if model == "bad-model":
                    # Первый кейс имеет ok LLM-вызов — не считается seq-1 outage
                    if case["id"] == "S01":
                        return _make_record(
                            case_id=case["id"],
                            model=model,
                            status="error",
                            stop_reason="api_transient",
                            llm_calls=[{"seq": 1, "attempt": 1, "status": "ok"}],
                        )
                    return _make_record(
                        case_id=case["id"],
                        model=model,
                        status="error",
                        stop_reason="api_transient",
                        llm_calls=[{"seq": 1, "attempt": 1, "status": "error"}],
                    )
                return _make_record(case_id=case["id"], model=model)

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = main(
                    [
                        "--models",
                        "bad-model",
                        "good-model",
                        "--repeats",
                        "1",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(rc, 0)
            # bad-model: S01 (с ok) сбрасывает счётчик, затем S02, S03, S04 -> break; S05 пропущен
            # good-model: все 5 кейсов выполнены
            self.assertEqual(
                called,
                [
                    ("bad-model", "S01"),
                    ("bad-model", "S02"),
                    ("bad-model", "S03"),
                    ("bad-model", "S04"),
                    ("good-model", "S01"),
                    ("good-model", "S02"),
                    ("good-model", "S03"),
                    ("good-model", "S04"),
                    ("good-model", "S05"),
                ],
            )

    def test_outage_breaker_stops_batch_after_three_embedding_failed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(
                cases_path,
                [{"id": f"S0{i}", "category": "typical", "question": f"q{i}"} for i in range(1, 5)],
            )
            called: list[tuple[str, str]] = []

            def fake_run(case, **kwargs):
                called.append((kwargs["model"], case["id"]))
                return _make_record(
                    case_id=case["id"],
                    model=kwargs["model"],
                    status="error",
                    stop_reason="embedding_failed",
                )

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = main(
                    [
                        "--models",
                        "model-a",
                        "model-b",
                        "--repeats",
                        "1",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(
                called,
                [("model-a", "S01"), ("model-a", "S02"), ("model-a", "S03")],
            )

    def test_outer_repeat_inner_case_ordering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(
                cases_path,
                [
                    {"id": "S01", "category": "typical", "question": "q1"},
                    {"id": "S02", "category": "typical", "question": "q2"},
                    {"id": "S03", "category": "typical", "question": "q3"},
                ],
            )
            order: list[tuple[str, int, str]] = []

            def fake_run(case, **kwargs):
                order.append((kwargs["model"], kwargs["repeat_idx"], case["id"]))
                return _make_record(
                    case_id=case["id"],
                    repeat_idx=kwargs["repeat_idx"],
                    model=kwargs["model"],
                )

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
            ):
                rc = main(
                    [
                        "--models",
                        "model-a",
                        "--repeats",
                        "2",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(
                order,
                [
                    ("model-a", 1, "S01"),
                    ("model-a", 1, "S02"),
                    ("model-a", 1, "S03"),
                    ("model-a", 2, "S01"),
                    ("model-a", 2, "S02"),
                    ("model-a", 2, "S03"),
                ],
            )

    def test_fatal_auth_exits_without_writing_jsonl_and_prints_sanitized_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(
                cases_path,
                [
                    {"id": "S01", "category": "typical", "question": "q1"},
                    {"id": "S02", "category": "typical", "question": "q2"},
                ],
            )

            def fake_run(case, **kwargs):
                if case["id"] == "S01":
                    return _make_record(case_id="S01", model=kwargs["model"])
                trace = kwargs["trace"]
                trace.record_llm_call(
                    {
                        "seq": 1,
                        "attempt": 1,
                        "status": "ok",
                        "input_tokens": 120,
                        "output_tokens": 35,
                        "cached_input_tokens": 20,
                        "reasoning_output_tokens": 5,
                    }
                )
                trace.record_embedding_call(
                    {
                        "seq": 1,
                        "attempt": 1,
                        "status": "ok",
                        "input_tokens": 14,
                    }
                )
                raise FatalAuthBillingError(
                    {"type": "AuthenticationError", "status_code": 401, "message": "invalid [REDACTED]"}
                )

            err_buf = io.StringIO()
            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", ""),
                patch("scripts.eval_economy.preflight_check", return_value=256),
                patch("scripts.eval_economy.openai.Client", return_value=MagicMock()),
                patch("scripts.eval_economy.run_single_case", side_effect=fake_run),
                contextlib.redirect_stderr(err_buf),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    main(
                        [
                            "--models",
                            "model-a",
                            "--repeats",
                            "1",
                            "--output",
                            str(output_path),
                        ]
                    )

            self.assertEqual(ctx.exception.code, 1)
            rows = _read_jsonl(output_path)
            self.assertEqual([r["case_id"] for r in rows], ["S01"])
            stderr_text = err_buf.getvalue()
            self.assertIn("401", stderr_text)
            self.assertIn("120", stderr_text)
            self.assertIn("35", stderr_text)
            self.assertIn("14", stderr_text)

    def test_main_creates_shared_clients_with_max_retries_zero_and_closes_them(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cases_path = tmp / "cases.jsonl"
            output_path = tmp / "runs.jsonl"
            _write_cases(cases_path, [{"id": "S01", "category": "typical", "question": "q1"}])

            created_clients: list[MagicMock] = []

            def make_client(**kwargs):
                client = MagicMock()
                client.init_kwargs = kwargs
                client.close = MagicMock()
                created_clients.append(client)
                return client

            with (
                patch("scripts.eval_economy.DEFAULT_CASES_PATH", cases_path),
                patch.object(config, "EMBEDDING_MODEL", "text-embedding-3-small"),
                patch.object(config, "BASE_URL", "https://llm.example.com/v1"),
                patch.object(config, "API_KEY", "llm-key"),
                patch.object(config, "EMBEDDING_BASE_URL", "https://emb.example.com/v1"),
                patch.object(config, "EMBEDDING_API_KEY", "emb-key"),
                patch("scripts.eval_economy.openai.Client", side_effect=make_client),
                patch("scripts.eval_economy.preflight_check", return_value=1536),
                patch(
                    "scripts.eval_economy.run_single_case",
                    side_effect=lambda case, **kw: _make_record(
                        case_id=case["id"], model=kw["model"]
                    ),
                ),
            ):
                rc = main(
                    [
                        "--models",
                        "model-a",
                        "model-b",
                        "--repeats",
                        "1",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(rc, 0)
            # 1 shared_emb_client + 2 shared_llm_client (по одному на модель)
            self.assertEqual(len(created_clients), 3)
            for client in created_clients:
                self.assertEqual(client.init_kwargs["max_retries"], 0)
                client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
