"""Unit-тесты для скрипта отчёта экономики scripts/report_economy.py."""

import contextlib
import io
import json
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.report_economy import (
    dedupe_runs,
    evaluate_outcome,
    main,
    quantile_linear,
    render_breakeven_svg,
    summarize_run,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARIFFS_PATH = PROJECT_ROOT / "evals" / "economy" / "tariffs.json"
CASES_PATH = PROJECT_ROOT / "evals" / "context" / "search_tables_cases.jsonl"


def _load_cases() -> dict[str, dict]:
    cases: dict[str, dict] = {}
    with CASES_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            cases[item["id"]] = item
    return cases


def _make_llm_call(
    *,
    seq: int = 1,
    attempt: int = 1,
    status: str = "ok",
    duration_s: float = 1.0,
    backoff_s: float = 0.0,
    input_tokens: int = 1000,
    cached_input_tokens: int = 0,
    output_tokens: int = 200,
    reasoning_output_tokens: int = 0,
    usage_missing: bool = False,
    provider_cost_usd: float | None = None,
    finish_reason: str | None = "stop",
    error: dict | None = None,
) -> dict:
    return {
        "seq": seq,
        "attempt": attempt,
        "status": status,
        "duration_s": duration_s,
        "backoff_s": backoff_s,
        "requested_model": "gpt-6-luna",
        "response_model": "gpt-6-luna" if status == "ok" else None,
        "upstream_provider": None,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "usage_missing": usage_missing,
        "finish_reason": finish_reason if status == "ok" else None,
        "tool_calls_count": 0,
        "provider_cost_usd": provider_cost_usd,
        "error": error,
    }


def _make_emb_call(
    *,
    seq: int = 1,
    attempt: int = 1,
    status: str = "ok",
    duration_s: float = 0.2,
    backoff_s: float = 0.0,
    model: str = "text-embedding-3-small",
    texts_count: int = 1,
    input_tokens: int = 500,
    usage_missing: bool = False,
    provider_cost_usd: float | None = None,
    error: dict | None = None,
) -> dict:
    return {
        "seq": seq,
        "attempt": attempt,
        "status": status,
        "duration_s": duration_s,
        "backoff_s": backoff_s,
        "model": model,
        "texts_count": texts_count,
        "input_tokens": input_tokens,
        "usage_missing": usage_missing,
        "provider_cost_usd": provider_cost_usd,
        "error": error,
    }


def _make_run(
    *,
    run_id: str = "20261226T120000Z_disputa_gpt-6-luna_S01_r1",
    case_id: str = "S01",
    category: str = "typical",
    subtype: str | None = None,
    repeat_idx: int = 1,
    model: str = "gpt-6-luna",
    embedder: str = "text-embedding-3-small",
    status: str = "completed",
    stop_reason: str | None = None,
    wall_clock_s: float = 5.0,
    sql_queries: list[dict] | None = None,
    answer: str = "Ответ с результатом.",
    llm_calls: list[dict] | None = None,
    embedding_calls: list[dict] | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "timestamp_utc": "2026-12-26T12:00:00Z",
        "case_id": case_id,
        "category": category,
        "subtype": subtype,
        "repeat_idx": repeat_idx,
        "harness": "baseline_memory",
        "provider": "disputa",
        "configured_model": model,
        "embedder": embedder,
        "config": {
            "temperature": 0.7,
            "max_tokens": 4096,
            "search_limits": 60,
            "max_llm_calls": 20,
            "max_run_seconds": 180.0,
            "pinned_provider": None,
            "prompt_date": "26.12.2026",
        },
        "status": status,
        "stop_reason": stop_reason,
        "error": None,
        "wall_clock_s": wall_clock_s,
        "execution": {
            "tool_calls_count": len(sql_queries or []),
            "tool_names": ["search_tables", "execute_sql"],
            "sql_queries": sql_queries if sql_queries is not None else [],
            "answer": answer,
        },
        "llm_calls": llm_calls if llm_calls is not None else [_make_llm_call()],
        "embedding_calls": embedding_calls if embedding_calls is not None else [_make_emb_call()],
    }


class TestReportEconomy(unittest.TestCase):
    """Проверка расчётов экономики, рубрики оценки, дедупликации, квантилей и SVG."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tariffs = json.loads(TARIFFS_PATH.read_text(encoding="utf-8"))
        cls.cases = _load_cases()

    def test_tariffs_file_has_required_models_and_embeddings(self) -> None:
        self.assertEqual(self.tariffs["updated_at"], "2026-12-26")
        self.assertEqual(
            self.tariffs["llm"]["qwen/qwen4-35b-a3b"]["p_in"],
            0.06,
        )
        self.assertEqual(
            self.tariffs["llm"]["qwen/qwen4-35b-a3b"]["p_cached"],
            0.02,
        )
        self.assertEqual(
            self.tariffs["llm"]["qwen/qwen4-35b-a3b"]["p_out"],
            0.36,
        )
        self.assertEqual(
            self.tariffs["llm"]["deepseek/deepseek-v4.1-flash"]["p_in"],
            0.30,
        )
        self.assertEqual(
            self.tariffs["llm"]["deepseek/deepseek-v4.1-flash"]["p_cached"],
            0.006,
        )
        self.assertEqual(
            self.tariffs["llm"]["deepseek/deepseek-v4.1-flash"]["p_out"],
            1.20,
        )
        self.assertEqual(self.tariffs["llm"]["gpt-6-luna"]["p_in"], 0.10)
        self.assertEqual(self.tariffs["llm"]["gpt-6-luna"]["p_cached"], 0.01)
        self.assertEqual(self.tariffs["llm"]["gpt-6-luna"]["p_out"], 0.50)
        self.assertEqual(self.tariffs["llm"]["claude-sonnet-5-5"]["p_in"], 2.00)
        self.assertEqual(self.tariffs["llm"]["claude-sonnet-5-5"]["p_cached"], 0.10)
        self.assertEqual(self.tariffs["llm"]["claude-sonnet-5-5"]["p_out"], 10.00)
        self.assertEqual(self.tariffs["embeddings"]["text-embedding-3-small"]["p_emb"], 0.02)
        self.assertEqual(self.tariffs["embeddings"]["hashing"]["p_emb"], 0.0)

    def test_quantile_linear_handles_single_value_and_interpolation(self) -> None:
        self.assertEqual(quantile_linear([42.5], 0.5), 42.5)
        self.assertEqual(quantile_linear([42.5], 0.9), 42.5)
        self.assertEqual(quantile_linear([42.5], 0.95), 42.5)
        self.assertAlmostEqual(quantile_linear([40.0, 10.0, 30.0, 20.0], 0.5), 25.0)
        self.assertAlmostEqual(quantile_linear([10.0, 20.0, 30.0, 40.0], 0.9), 37.0)
        self.assertAlmostEqual(quantile_linear([10.0, 20.0, 30.0, 40.0], 0.95), 38.5)
        with self.assertRaises(ValueError):
            quantile_linear([], 0.5)

    def test_summarize_run_separates_llm_and_embedding_costs_and_tokens(self) -> None:
        # gpt-6-luna: p_in=0.10, p_cached=0.01, p_out=0.50; text-embedding-3-small: p_emb=0.02
        run = _make_run(
            model="gpt-6-luna",
            embedder="text-embedding-3-small",
            wall_clock_s=10.0,
            llm_calls=[
                _make_llm_call(
                    seq=1,
                    attempt=1,
                    status="ok",
                    input_tokens=1_000_000,
                    cached_input_tokens=200_000,
                    output_tokens=100_000,
                    provider_cost_usd=0.132,
                ),
                # Платная ошибка с usage_missing=False должна учитываться
                _make_llm_call(
                    seq=2,
                    attempt=1,
                    status="error",
                    input_tokens=200_000,
                    cached_input_tokens=0,
                    output_tokens=50_000,
                    usage_missing=False,
                    provider_cost_usd=0.045,
                ),
                _make_llm_call(
                    seq=2,
                    attempt=2,
                    status="ok",
                    backoff_s=2.0,
                    input_tokens=200_000,
                    cached_input_tokens=0,
                    output_tokens=100_000,
                    provider_cost_usd=0.070,
                ),
            ],
            embedding_calls=[
                _make_emb_call(
                    seq=1,
                    attempt=1,
                    status="error",
                    input_tokens=0,
                    usage_missing=True,
                ),
                _make_emb_call(
                    seq=1,
                    attempt=2,
                    status="ok",
                    backoff_s=1.5,
                    input_tokens=500_000,
                ),
            ],
        )
        summary = summarize_run(run, self.tariffs)
        self.assertEqual(summary["llm_input_tokens"], 1_400_000)
        self.assertEqual(summary["llm_cached_input_tokens"], 200_000)
        self.assertEqual(summary["llm_output_tokens"], 250_000)
        self.assertEqual(summary["llm_total_tokens"], 1_650_000)
        self.assertEqual(summary["embedding_input_tokens"], 500_000)

        # LLM cost: (1.2M * 0.10 + 0.2M * 0.01 + 0.25M * 0.50) = 0.12 + 0.002 + 0.125 = 0.247
        self.assertAlmostEqual(summary["llm_cost_usd"], 0.247, places=9)
        # Emb cost: 0.5M * 0.02 = 0.010
        self.assertAlmostEqual(summary["emb_cost_usd"], 0.010, places=9)
        self.assertAlmostEqual(summary["run_cost_usd"], 0.257, places=9)
        self.assertTrue(summary["provider_cost_complete"])
        self.assertAlmostEqual(summary["llm_provider_cost_usd"], 0.247, places=9)
        self.assertTrue(summary["has_ok_llm"])
        self.assertFalse(summary["has_missing_usage"])
        self.assertEqual(summary["retry_count"], 2)
        self.assertAlmostEqual(summary["llm_backoff_s"], 2.0)
        self.assertAlmostEqual(summary["total_backoff_s"], 3.5)
        # Из wall_clock вычитается только llm_backoff_s (эмбеддинги могут идти параллельно)
        self.assertAlmostEqual(summary["net_active_s"], 8.0)

        # Аномалия cached_input_tokens > input_tokens даёт предупреждение и не уводит uncached в минус
        anomalous = _make_run(
            llm_calls=[
                _make_llm_call(input_tokens=100, cached_input_tokens=150, output_tokens=10)
            ],
            embedding_calls=[],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            anom_summary = summarize_run(anomalous, self.tariffs)
        self.assertEqual(len(caught), 1)
        self.assertGreaterEqual(anom_summary["llm_cost_usd"], 0.0)

        # Отсутствие тарифа вызывает KeyError
        unknown = _make_run(model="unknown/model")
        with self.assertRaises(KeyError):
            summarize_run(unknown, self.tariffs)

    def test_usage_complete_zero_ok_llm_and_failed_embedding_semantics(self) -> None:
        # 0 ok LLM-вызовов -> has_ok_llm=False, provider_cost_complete=False
        zero_ok = _make_run(
            status="error",
            stop_reason="api_transient",
            llm_calls=[
                _make_llm_call(
                    status="error",
                    input_tokens=0,
                    output_tokens=0,
                    usage_missing=True,
                    provider_cost_usd=None,
                )
            ],
            embedding_calls=[],
        )
        s_zero = summarize_run(zero_ok, self.tariffs)
        self.assertFalse(s_zero["has_ok_llm"])
        self.assertFalse(s_zero["has_missing_usage"])
        self.assertFalse(s_zero["provider_cost_complete"])
        self.assertIsNone(s_zero["llm_provider_cost_usd"])

        # ok LLM + failed 1st embedding + ok 2nd embedding -> has_ok_llm=True, has_missing_usage=False
        ok_with_emb_retry = _make_run(
            llm_calls=[_make_llm_call(status="ok", usage_missing=False, provider_cost_usd=0.001)],
            embedding_calls=[
                _make_emb_call(seq=1, attempt=1, status="error", input_tokens=0, usage_missing=True),
                _make_emb_call(seq=1, attempt=2, status="ok", input_tokens=20, usage_missing=False),
            ],
        )
        s_retry = summarize_run(ok_with_emb_retry, self.tariffs)
        self.assertTrue(s_retry["has_ok_llm"])
        self.assertFalse(s_retry["has_missing_usage"])
        self.assertTrue(s_retry["provider_cost_complete"])

        # ok embedding с usage_missing=True -> has_missing_usage=True
        ok_missing_emb = _make_run(
            llm_calls=[_make_llm_call(status="ok", usage_missing=False)],
            embedding_calls=[_make_emb_call(status="ok", input_tokens=0, usage_missing=True)],
        )
        s_missing = summarize_run(ok_missing_emb, self.tariffs)
        self.assertTrue(s_missing["has_ok_llm"])
        self.assertTrue(s_missing["has_missing_usage"])

    def test_evaluate_outcome_rejects_preview_select_star_limit_and_pragma_tvf(self) -> None:
        bad_queries = [
            "SELECT * FROM HumanResources_Employee LIMIT 5",
            "SELECT * FROM pragma_table_info('HumanResources_Employee')",
            "SELECT name FROM sqlite_master WHERE type='table'",
            "PRAGMA table_info(HumanResources_Employee)",
            "SELECT 1",
        ]
        for sql in bad_queries:
            with self.subTest(sql=sql):
                run = _make_run(
                    case_id="S01",
                    sql_queries=[{"query": sql, "success": True, "result_count": 5}],
                )
                solved, reason = evaluate_outcome(run, self.cases["S01"], {})
                self.assertFalse(solved)
                self.assertTrue(reason)

        # Комментарий с PRAGMA не должен мешать валидному запросу, но чистый PRAGMA должен отклоняться
        # Также сырые маркеры tool_call отклоняются
        raw_markup_run = _make_run(
            case_id="S01",
            sql_queries=[
                {
                    "query": "SELECT COUNT(*) FROM HumanResources_Employee WHERE CurrentFlag = 1",
                    "success": True,
                    "result_count": 1,
                }
            ],
            answer="<tool_call>broken</tool_call>",
        )
        solved, reason = evaluate_outcome(raw_markup_run, self.cases["S01"], {})
        self.assertFalse(solved)
        self.assertIn("raw_markup", reason)

    def test_evaluate_outcome_identifier_boundaries_prevent_prefix_collision(self) -> None:
        # S11 допускает Sales_SalesOrderHeader или Sales_SalesPerson, но НЕ Sales_SalesPersonQuotaHistory
        run = _make_run(
            case_id="S11",
            category="edge",
            subtype="mixed_language",
            sql_queries=[
                {
                    "query": "SELECT BusinessEntityID, SalesQuota FROM Sales_SalesPersonQuotaHistory",
                    "success": True,
                    "result_count": 17,
                }
            ],
        )
        solved, _ = evaluate_outcome(run, self.cases["S11"], {})
        self.assertFalse(solved)

        # А точное совпадение альтернативной таблицы Sales_SalesPerson проходит
        valid_alt = _make_run(
            case_id="S11",
            category="edge",
            subtype="mixed_language",
            sql_queries=[
                {
                    "query": "SELECT BusinessEntityID, SalesLastYear FROM Sales_SalesPerson",
                    "success": True,
                    "result_count": 17,
                }
            ],
        )
        solved_alt, _ = evaluate_outcome(valid_alt, self.cases["S11"], {})
        self.assertTrue(solved_alt)

    def test_evaluate_outcome_s06_allows_zero_rows_and_s07_allows_two_queries_while_s08_requires_join(self) -> None:
        # S06: 0 строк разрешено, и 2 отдельных запроса допустимы
        s06_two_zero = _make_run(
            case_id="S06",
            category="complex",
            sql_queries=[
                {
                    "query": "SELECT BusinessEntityID, SUM(SalesQuota) FROM Sales_SalesPersonQuotaHistory GROUP BY BusinessEntityID",
                    "success": True,
                    "result_count": 0,
                },
                {
                    "query": "SELECT SalesPersonID, SUM(SubTotal) FROM Sales_SalesOrderHeader GROUP BY SalesPersonID",
                    "success": True,
                    "result_count": 0,
                },
            ],
        )
        self.assertTrue(evaluate_outcome(s06_two_zero, self.cases["S06"], {})[0])

        # S01: 0 строк отклоняется
        s01_zero = _make_run(
            case_id="S01",
            sql_queries=[
                {
                    "query": "SELECT COUNT(*) FROM HumanResources_Employee WHERE CurrentFlag = 99",
                    "success": True,
                    "result_count": 0,
                }
            ],
        )
        self.assertFalse(evaluate_outcome(s01_zero, self.cases["S01"], {})[0])

        # S07: 2 отдельных запроса допустимы
        s07_two = _make_run(
            case_id="S07",
            category="complex",
            sql_queries=[
                {
                    "query": "SELECT DepartmentID, COUNT(*) FROM HumanResources_EmployeeDepartmentHistory WHERE EndDate IS NULL GROUP BY DepartmentID",
                    "success": True,
                    "result_count": 16,
                },
                {
                    "query": "SELECT DepartmentID, Name FROM HumanResources_Department",
                    "success": True,
                    "result_count": 16,
                },
            ],
        )
        self.assertTrue(evaluate_outcome(s07_two, self.cases["S07"], {})[0])

        # S08: раздельные запросы без единого JOIN отклоняются
        s08_split = _make_run(
            case_id="S08",
            category="complex",
            sql_queries=[
                {"query": "SELECT ProductID, LineTotal FROM Sales_SalesOrderDetail", "success": True, "result_count": 20},
                {"query": "SELECT ProductID, ProductSubcategoryID FROM Production_Product", "success": True, "result_count": 20},
                {"query": "SELECT ProductSubcategoryID, ProductCategoryID FROM Production_ProductSubcategory", "success": True, "result_count": 20},
                {"query": "SELECT ProductCategoryID, Name FROM Production_ProductCategory", "success": True, "result_count": 4},
            ],
        )
        self.assertFalse(evaluate_outcome(s08_split, self.cases["S08"], {})[0])

        # S08: единый JOIN всех 4 таблиц проходит
        s08_join = _make_run(
            case_id="S08",
            category="complex",
            sql_queries=[
                {
                    "query": (
                        "SELECT c.Name, SUM(d.LineTotal) AS rev "
                        "FROM Sales_SalesOrderDetail d "
                        "JOIN Production_Product p ON p.ProductID = d.ProductID "
                        "JOIN Production_ProductSubcategory sc ON sc.ProductSubcategoryID = p.ProductSubcategoryID "
                        "JOIN Production_ProductCategory c ON c.ProductCategoryID = sc.ProductCategoryID "
                        "GROUP BY c.Name"
                    ),
                    "success": True,
                    "result_count": 4,
                }
            ],
        )
        self.assertTrue(evaluate_outcome(s08_join, self.cases["S08"], {})[0])

    def test_evaluate_outcome_s13_s14_requires_manual_verdict_and_prints_stub_when_missing(self) -> None:
        s13 = _make_run(
            run_id="run_s13_missing",
            case_id="S13",
            category="edge",
            subtype="ambiguous",
            answer="Какие заказы показать: покупателей или поставщиков?",
        )
        s14 = _make_run(
            run_id="run_s14_ok",
            case_id="S14",
            category="edge",
            subtype="no_data",
            answer="Данных о чистой прибыли и долге в базе нет.",
        )

        # Прямой вызов без вердикта падает
        with self.assertRaises(KeyError):
            evaluate_outcome(s13, self.cases["S13"], {})

        # При наличии вердикта возвращает его
        solved, reason = evaluate_outcome(
            s14,
            self.cases["S14"],
            {"run_s14_ok": {"solved": True, "note": "честно отказалась"}},
        )
        self.assertTrue(solved)
        self.assertIn("честно отказалась", reason)

        # CLI падает и печатает JSON-шаблон с run_id и answer незаполненного S13
        with tempfile.TemporaryDirectory() as tmp:
            runs_path = Path(tmp) / "runs.jsonl"
            verdicts_path = Path(tmp) / "manual_verdicts.json"
            runs_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in (s13, s14)) + "\n",
                encoding="utf-8",
            )
            verdicts_path.write_text(
                json.dumps({"run_s14_ok": {"solved": True, "note": "ok"}}, ensure_ascii=False),
                encoding="utf-8",
            )
            stderr_buf = io.StringIO()
            stdout_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf), contextlib.redirect_stdout(stdout_buf):
                rc = main(
                    [
                        "--input",
                        str(runs_path),
                        "--tariffs",
                        str(TARIFFS_PATH),
                        "--cases",
                        str(CASES_PATH),
                        "--manual-verdicts",
                        str(verdicts_path),
                    ]
                )
            self.assertNotEqual(rc, 0)
            err_text = stderr_buf.getvalue()
            self.assertIn("run_s13_missing", err_text)
            self.assertIn("Какие заказы показать", err_text)

    def test_primary_quantiles_include_length_truncated_and_exclude_api_transient(self) -> None:
        # 1) completed (wall_clock=10, cost counted)
        r_ok = _make_run(
            run_id="r_ok",
            case_id="S01",
            repeat_idx=1,
            wall_clock_s=10.0,
            sql_queries=[
                {"query": "SELECT COUNT(*) FROM HumanResources_Employee", "success": True, "result_count": 1}
            ],
            llm_calls=[_make_llm_call(input_tokens=100_000, output_tokens=10_000)],
            embedding_calls=[_make_emb_call(input_tokens=100_000)],
        )
        # 2) length_truncated (wall_clock=50) -> ДОЛЖЕН попасть в основную таблицу
        r_len = _make_run(
            run_id="r_len",
            case_id="S02",
            repeat_idx=1,
            status="error",
            stop_reason="length_truncated",
            wall_clock_s=50.0,
            answer="",
            llm_calls=[_make_llm_call(input_tokens=200_000, output_tokens=40_000, finish_reason="length")],
            embedding_calls=[_make_emb_call(input_tokens=200_000)],
        )
        # 3) api_transient на S03 r1 (wall_clock=100) -> ИСКЛЮЧЁН из основной таблицы,
        # но его стоимость учитывается в cost_per_solved_task при --retry-transient
        r_trans_old = _make_run(
            run_id="r_trans_old",
            case_id="S03",
            repeat_idx=1,
            status="error",
            stop_reason="api_transient",
            wall_clock_s=100.0,
            answer="",
            llm_calls=[_make_llm_call(input_tokens=500_000, output_tokens=0)],
            embedding_calls=[],
        )
        # 4) Повторный прогон S03 r1 тоже api_transient (для проверки исключения последней записи)
        r_trans_new = _make_run(
            run_id="r_trans_new",
            case_id="S03",
            repeat_idx=1,
            status="error",
            stop_reason="api_transient",
            wall_clock_s=120.0,
            answer="",
            llm_calls=[_make_llm_call(input_tokens=300_000, output_tokens=0)],
            embedding_calls=[],
        )

        latest, all_runs = dedupe_runs([r_ok, r_len, r_trans_old, r_trans_new])
        self.assertEqual(len(latest), 3)
        self.assertEqual(len(all_runs), 4)
        self.assertEqual([r["run_id"] for r in latest], ["r_ok", "r_len", "r_trans_new"])

        with tempfile.TemporaryDirectory() as tmp:
            runs_path = Path(tmp) / "runs.jsonl"
            out_md = Path(tmp) / "report.md"
            runs_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in (r_ok, r_len, r_trans_old, r_trans_new))
                + "\n",
                encoding="utf-8",
            )
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = main(
                    [
                        "--input",
                        str(runs_path),
                        "--tariffs",
                        str(TARIFFS_PATH),
                        "--cases",
                        str(CASES_PATH),
                        "--manual-verdicts",
                        str(Path(tmp) / "nonexistent.json"),
                        "--output-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            md = stdout_buf.getvalue()
            self.assertEqual(md, out_md.read_text(encoding="utf-8"))
            # Основная выборка: [10.0, 50.0] -> N=2, p50=30.00, p95=48.00 (100 и 120 исключены)
            self.assertIn("N=2", md)
            self.assertIn("30.00", md)
            self.assertIn("48.00", md)
            # LLM и эмбеддинги выведены раздельно + cost_per_solved_task учитывает все 4 записи
            # r_ok: llm 0.015, emb 0.002; r_len: llm 0.040, emb 0.004;
            # r_trans_old: llm 0.050; r_trans_new: llm 0.030 -> total=0.141, solved=1
            self.assertIn("0.1410", md)
            self.assertIn("llm_cost_usd", md)
            self.assertIn("emb_cost_usd", md)
            self.assertIn("execution proxy", md)

    def test_render_breakeven_svg_writes_valid_svg(self) -> None:
        series = {
            "x_max": 10000.0,
            "api_lines": [
                {"label": "gpt-6-luna", "cost_per_task": 0.012, "color": "#2563eb"},
                {"label": "claude-sonnet-5-5", "cost_per_task": 0.08, "color": "#dc2626"},
            ],
            "server": {
                "label": "Self-hosted Qwen4-35B",
                "fixed_monthly_usd": 300.0,
                "variable_per_task_usd": 0.002,
                "capacity_tasks_per_month": 6000.0,
                "color": "#059669",
            },
            "expected_load": 5000.0,
            "title": "API vs Self-hosted & Breakeven",
        }
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "charts" / "breakeven.svg"
            render_breakeven_svg(series, svg_path)
            raw = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("gpt-6-luna", raw)
            self.assertIn("claude-sonnet-5-5", raw)
            self.assertIn("Self-hosted Qwen4-35B", raw)
            # Экранирование XML-символов в заголовке
            self.assertIn("API vs Self-hosted &amp; Breakeven", raw)
            self.assertIn("<polyline", raw)
            self.assertIn("<line", raw)
            self.assertIn("<circle", raw)

    def test_render_breakeven_svg_log_scale(self) -> None:
        series = {
            "x_max": 80000.0,
            "y_scale": "log",
            "y_min": 0.5,
            "api_lines": [
                {"label": "gpt-6-luna (API)", "cost_per_task": 0.001085, "color": "#16a34a"},
                {"label": "claude-sonnet-5-5 (API)", "cost_per_task": 0.058669, "color": "#dc2626"},
            ],
            "server": {
                "label": "Сервер 1× H100 80GB",
                "fixed_monthly_usd": 1793.0,
                "variable_per_task_usd": 0.000031,
                "capacity_tasks_per_month": 70000.0,
                "color": "#111827",
            },
            "expected_load": 500.0,
            "title": "Log Y Breakeven",
        }
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "breakeven_log.svg"
            render_breakeven_svg(series, svg_path)
            raw = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("лог. шкала", raw)
            self.assertIn("$10", raw)
            self.assertIn("$100", raw)
            self.assertIn("$1k", raw)
            self.assertIn("BE 30.6k", raw)


if __name__ == "__main__":
    unittest.main()
