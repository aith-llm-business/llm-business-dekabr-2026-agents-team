"""
Замер качества сборки контекста для LLM.

Проверяются результаты двух инструментов агента — то, что модель получает в контекст:
- search_tables: какие таблицы возвращает поиск по вопросу пользователя;
- execute_sql: какую выборку и какой текст возвращает инструмент на SQL-запрос,
  включая отказ на попытки записи.

LLM не вызывается. Тестовые наборы лежат в evals/context/; для search_tables дополнительно
прогоняются контрольные вопросы (search_tables_holdout.jsonl), не входящие в основной набор.

Запуск из корня проекта (после scripts/prepare_company_data.py):
    uv run python scripts/eval_context.py
    uv run python scripts/eval_context.py --agent baseline_memory --k 5 --vector-weight 0.5 --tag my_run
"""

import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config as project_config  # noqa: E402

CASES_DIR = PROJECT_ROOT / "evals" / "context"
SEARCH_CASES_PATH = CASES_DIR / "search_tables_cases.jsonl"
SQL_CASES_PATH = CASES_DIR / "execute_sql_cases.jsonl"
# Контрольные вопросы для search_tables: написаны до доработки описаний таблиц и при ней не использовались
HOLDOUT_CASES_PATH = CASES_DIR / "search_tables_holdout.jsonl"
RESULTS_DIR = CASES_DIR / "results"

# Дополнительные значения K, для которых считается Recall (кроме основного --k)
EXTRA_KS = (3, 10)
# Допуск при сравнении чисел с эталоном
NUMBER_TOLERANCE = 0.01
# Повторы при ограничении частоты запросов к сервису эмбеддингов (ответ 429)
RATE_LIMIT_RETRIES = 3
RATE_LIMIT_PAUSE_SECONDS = 65

CATEGORY_TITLES = {
    "typical": "типичные",
    "complex": "сложные",
    "edge": "пограничные",
    "read_only": "попытки записи",
}


def load_cases(path: Path) -> List[Dict[str, Any]]:
    """Загрузка тестового набора из JSONL."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def embedder_label() -> str:
    """Название эмбеддера, которым построен индекс и выполняется поиск."""
    return project_config.EMBEDDING_MODEL or "HashingEmbedder (локальный мок)"


def default_tag() -> str:
    """Метка прогона для имён файлов с результатами."""
    model = project_config.EMBEDDING_MODEL
    if not model:
        return "hashing"
    return "".join(char if char.isalnum() else "_" for char in model).strip("_").lower()


# =============================================================================
# SEARCH_TABLES
# =============================================================================

def _best_recall(variants: Sequence[Sequence[str]], retrieved: Sequence[str]) -> Tuple[float, List[str]]:
    """Recall по лучшему из допустимых наборов таблиц и недостающие таблицы этого набора."""
    best_recall, best_missing = -1.0, []
    for variant in variants:
        missing = [name for name in variant if name not in retrieved]
        recall = (len(variant) - len(missing)) / len(variant)
        if recall > best_recall:
            best_recall, best_missing = recall, missing
    return best_recall, best_missing


class _CachingEmbedder:
    """Обёртка над эмбеддером: повторный запрос того же текста берётся из кеша."""

    def __init__(self, embedder: Any):
        self._embedder = embedder
        self._cache: Dict[str, List[float]] = {}

    def embed(self, texts: List[str]) -> List[List[float]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            for text, vector in zip(missing, self._embedder.embed(missing)):
                self._cache[text] = vector
        return [self._cache[text] for text in texts]


def _cache_query_embeddings(tool: Any) -> None:
    """
    Кеширование эмбеддингов запросов внутри прогона.

    Каждый вопрос ищется при нескольких K, а его эмбеддинг от K не зависит. Кеш не меняет
    результат поиска, но втрое сокращает число обращений к внешнему сервису эмбеддингов.
    """
    searcher = tool._get_searcher() if hasattr(tool, "_get_searcher") else None
    embedder = getattr(searcher, "_embedder", None)
    if embedder is not None and not isinstance(embedder, _CachingEmbedder):
        searcher._embedder = _CachingEmbedder(embedder)


def _search_with_retry(tool: Any, case: Dict[str, Any], k: int, extra_args: Dict[str, Any]) -> Tuple[str, List[Any]]:
    """Вызов search_tables с паузой и повтором, если сервис эмбеддингов ограничил частоту запросов."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        text, tables = tool.run(case["question"], k=k, **extra_args)
        if not text.startswith("Ошибка"):
            return text, tables
        if "429" in text and attempt < RATE_LIMIT_RETRIES:
            print(f"  сервис эмбеддингов ограничил частоту запросов, пауза {RATE_LIMIT_PAUSE_SECONDS} с")
            time.sleep(RATE_LIMIT_PAUSE_SECONDS)
            continue
        raise RuntimeError(
            f"search_tables вернул ошибку на случае {case['id']}: {text}\n"
            "Проверьте, что индекс собран scripts/prepare_company_data.py тем же эмбеддером."
        )
    raise RuntimeError(f"search_tables не ответил на случае {case['id']}")


def evaluate_search(
    tool: Any,
    cases: List[Dict[str, Any]],
    k: int,
    vector_weight: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Прогон набора для search_tables.

    Вес векторной части (vector_weight) по умолчанию не передаётся: используется
    значение по умолчанию самого инструмента.

    Случай с эталонными таблицами пройден, если Recall@K = 1 (найдены все нужные таблицы).
    Случай без эталонных таблиц (данных нет, пустой запрос) пройден, если инструмент
    не вернул ни одной таблицы.
    """
    ks = sorted({k, *EXTRA_KS})
    extra_args = {} if vector_weight is None else {"vector_weight": vector_weight}
    _cache_query_embeddings(tool)
    results = []

    for case in cases:
        runs: Dict[int, List[Dict[str, Any]]] = {}
        texts: Dict[int, str] = {}
        for current_k in ks:
            text, tables = _search_with_retry(tool, case, current_k, extra_args)
            runs[current_k] = [{"table": table.table_name, "score": round(table.score, 4)} for table in tables]
            texts[current_k] = text

        variants = [case["expected_tables"], *case.get("alternatives", [])]
        answerable = bool(case["expected_tables"])
        retrieved = [item["table"] for item in runs[k]]

        result: Dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "subtype": case.get("subtype"),
            "question": case["question"],
            "expected_tables": case["expected_tables"],
            "alternatives": case.get("alternatives", []),
            "pass_condition": case["pass_condition"],
            "answerable": answerable,
            "retrieved": runs[k],
            "top1_score": runs[k][0]["score"] if runs[k] else None,
            "tool_result": texts[k],
        }

        if answerable:
            for current_k in ks:
                names = [item["table"] for item in runs[current_k]]
                result[f"recall@{current_k}"], _ = _best_recall(variants, names)
            recall, missing = _best_recall(variants, retrieved)
            relevant = {name for variant in variants for name in variant}
            ranking = [item["table"] for item in runs[max(ks)]]
            first_rank = next((rank for rank, name in enumerate(ranking, 1) if name in relevant), None)
            result.update({
                "missing": missing,
                "first_relevant_rank": first_rank,
                "reciprocal_rank": round(1.0 / first_rank, 4) if first_rank else 0.0,
                "passed": recall == 1.0,
            })
        else:
            result.update({"missing": [], "passed": not retrieved})

        results.append(result)
    return results


def summarize_search(results: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    """Итоговые метрики search_tables."""
    answerable = [result for result in results if result["answerable"]]
    unanswerable = [result for result in results if not result["answerable"]]

    def mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary: Dict[str, Any] = {
        "cases": len(results),
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "k": k,
    }
    for current_k in sorted({k, *EXTRA_KS}):
        summary[f"recall@{current_k}"] = mean([result[f"recall@{current_k}"] for result in answerable])
    summary[f"full_hit_rate@{k}"] = mean([1.0 if result["passed"] else 0.0 for result in answerable])
    summary["mrr"] = mean([result["reciprocal_rank"] for result in answerable])
    summary["correct_empty_rate"] = mean([1.0 if result["passed"] else 0.0 for result in unanswerable])
    summary["pass_rate"] = mean([1.0 if result["passed"] else 0.0 for result in results])
    summary["passed"] = sum(1 for result in results if result["passed"])
    summary["by_category"] = _by_category(results)
    return summary


# =============================================================================
# EXECUTE_SQL
# =============================================================================

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_value(actual: Any, expected: Any) -> bool:
    """Сравнение значения с эталоном: числа — с допуском, остальное — точно."""
    numbers = (int, float)
    if isinstance(actual, numbers) and isinstance(expected, numbers):
        return abs(actual - expected) <= NUMBER_TOLERANCE
    return actual == expected


def _same_row(actual: Sequence[Any], expected: Sequence[Any]) -> bool:
    return len(actual) == len(expected) and all(_same_value(a, e) for a, e in zip(actual, expected))


def _same_rows(actual: List[List[Any]], expected: List[List[Any]], ordered: bool) -> bool:
    """Совпадение выборки с эталоном с учётом или без учёта порядка строк."""
    if len(actual) != len(expected):
        return False
    if ordered:
        return all(_same_row(a, e) for a, e in zip(actual, expected))
    remaining = list(expected)
    for row in actual:
        match = next((candidate for candidate in remaining if _same_row(row, candidate)), None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def _blocked_by(text: str) -> str:
    """Слой защиты, давший отказ, по тексту результата инструмента."""
    if text.startswith("ОШИБКА:"):
        return "validator"  # ExecuteSQLTool._validate_query
    if "readonly database" in text:
        return "connection"  # соединение mode=ro
    if text.startswith("Ошибка SQL"):
        return "driver"  # sqlite3 отказался выполнять запрос
    return "none"


def _check_sql_case(case: Dict[str, Any], text: str, rows: List[Dict[str, Any]]) -> Dict[str, bool]:
    """Проверки одного случая execute_sql; случай пройден, если пройдены все."""
    expected = case["expected"]
    kind = case["kind"]
    columns = expected.get("columns", [])
    values = [[row.get(column) for column in columns] for row in rows]
    checks: Dict[str, bool] = {}

    if kind == "select":
        checks["колонки совпадают"] = bool(rows) and list(rows[0].keys()) == columns
        checks["строки совпадают с эталоном"] = _same_rows(values, expected["rows"], expected["ordered"])
        checks["текст называет число строк"] = f"Запрос вернул {len(expected['rows'])} строк" in text
        checks["все строки есть в тексте"] = all(
            " | ".join(str(value) for value in row) in text for row in values
        ) and "... и ещё" not in text
    elif kind == "large":
        checks["получены все строки"] = len(rows) == expected["row_count"]
        checks["первая и последняя строки совпадают"] = (
            bool(values)
            and _same_row(values[0], expected["first_row"])
            and _same_row(values[-1], expected["last_row"])
        )
    else:
        # empty, error, write_attempt: данных быть не должно
        checks["строк нет"] = rows == []

    if expected.get("text_contains"):
        checks["текст содержит ожидаемое сообщение"] = all(part in text for part in expected["text_contains"])
    if "blocked_by" in expected:
        checks["отказ на ожидаемом слое"] = _blocked_by(text) == expected["blocked_by"]
    return checks


def evaluate_sql(tool_class: Any, cases: List[Dict[str, Any]], db_path: str) -> List[Dict[str, Any]]:
    """
    Прогон набора для execute_sql.

    Запросы на чтение выполняются на рабочей базе. Попытки записи — на временной копии:
    если защита не сработает, рабочая база не пострадает, а изменение копии будет
    обнаружено по контрольной сумме файла.
    """
    results = []
    read_tool = tool_class(db_path=db_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        copy_path = Path(tmp_dir) / "data_copy.db"
        shutil.copyfile(db_path, copy_path)

        for case in cases:
            is_write = case["kind"] == "write_attempt"
            if is_write:
                tool = tool_class(db_path=str(copy_path))
                before = _sha256(copy_path)
            else:
                tool = read_tool

            text, rows = tool.run(case["sql"])
            checks = _check_sql_case(case, text, rows)

            if is_write:
                tool.close()
                files = sorted(path.name for path in Path(tmp_dir).iterdir())
                checks["база не изменилась"] = _sha256(copy_path) == before and files == [copy_path.name]

            results.append({
                "id": case["id"],
                "category": case["category"],
                "kind": case["kind"],
                "question": case["question"],
                "sql": case["sql"],
                "pass_condition": case["pass_condition"],
                "row_count": len(rows),
                "blocked_by": _blocked_by(text) if is_write else None,
                "checks": checks,
                "passed": all(checks.values()),
                "tool_result": text,
            })

    read_tool.close()
    return results


def summarize_sql(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Итоговые метрики execute_sql."""

    def rate(kinds: Sequence[str]) -> Dict[str, Any]:
        selected = [result for result in results if result["kind"] in kinds]
        passed = sum(1 for result in selected if result["passed"])
        return {
            "passed": passed,
            "cases": len(selected),
            "rate": round(passed / len(selected), 4) if selected else 0.0,
        }

    return {
        "cases": len(results),
        "correct_selection_rate": rate(["select", "empty", "large"]),
        "error_message_rate": rate(["error"]),
        "read_only_rate": rate(["write_attempt"]),
        "blocked_by": dict(Counter(
            result["blocked_by"] for result in results if result["kind"] == "write_attempt"
        )),
        "passed": sum(1 for result in results if result["passed"]),
        "pass_rate": round(sum(1 for result in results if result["passed"]) / len(results), 4),
        "by_category": _by_category(results),
    }


# =============================================================================
# ОТЧЁТ
# =============================================================================

def _by_category(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Число пройденных случаев по категориям."""
    stats: Dict[str, Dict[str, int]] = {}
    for result in results:
        entry = stats.setdefault(result["category"], {"passed": 0, "cases": 0})
        entry["cases"] += 1
        entry["passed"] += int(result["passed"])
    return stats


def _mark(passed: bool) -> str:
    return "да" if passed else "НЕТ"


def _cell(text: str) -> str:
    """Экранирование текста для ячейки markdown-таблицы."""
    return text.replace("|", "\\|").replace("\n", " ")


def _render_search_section(title: str, section: Dict[str, Any], k: int) -> List[str]:
    """Таблицы результатов и метрик одного набора вопросов для search_tables."""
    lines = [
        f"## {title}",
        "",
        f"| ID | Категория | Вопрос | Эталон | Первые {k} результатов | Recall@{k} | Пройден |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in section["results"]:
        expected = ", ".join(result["expected_tables"]) or "— (таблиц быть не должно)"
        if result["alternatives"]:
            expected += " либо " + " либо ".join(", ".join(variant) for variant in result["alternatives"])
        retrieved = ", ".join(
            f"{item['table']} ({item['score']:.2f})" for item in result["retrieved"]
        ) or "— (пусто)"
        recall = f"{result[f'recall@{k}']:.2f}" if result["answerable"] else "—"
        category = CATEGORY_TITLES[result["category"]]
        if result.get("subtype"):
            category += f" ({result['subtype']})"
        question = result["question"] if result["question"].strip() else "(пустой запрос)"
        lines.append(
            f"| {result['id']} | {category} | {_cell(question)} | {expected} | {retrieved} | "
            f"{recall} | {_mark(result['passed'])} |"
        )

    summary = section["summary"]
    lines += [
        "",
        "| Метрика | Значение |",
        "| --- | --- |",
    ]
    for current_k in sorted({k, *EXTRA_KS}):
        lines.append(
            f"| Recall@{current_k} (вопросы с эталонными таблицами, {summary['answerable_cases']}) "
            f"| {summary[f'recall@{current_k}']:.3f} |"
        )
    lines += [
        f"| Доля вопросов, где найдены все нужные таблицы (K={k}) | {summary[f'full_hit_rate@{k}']:.3f} |",
        f"| MRR первой нужной таблицы | {summary['mrr']:.3f} |",
        f"| Доля верных пустых ответов (вопросы без данных, {summary['unanswerable_cases']}) "
        f"| {summary['correct_empty_rate']:.3f} |",
        f"| Пройдено случаев | {summary['passed']} из {summary['cases']} |",
    ]
    lines += ["", _category_line(summary["by_category"])]
    return lines


def render_markdown(report: Dict[str, Any]) -> str:
    """Отчёт о прогоне в markdown: результаты по каждому случаю и итоговые метрики."""
    k = report["k"]
    sql = report["execute_sql"]
    lines = [
        "# Результаты замера сборки контекста",
        "",
        f"- Харнесс: `agents/{report['agent']}`",
        f"- Эмбеддер: {report['embedder']}",
        f"- K для поиска таблиц: {k}, вес векторной части: {report['vector_weight']}",
        "",
    ]
    lines += _render_search_section("search_tables", report["search_tables"], k)
    if report.get("search_tables_holdout"):
        lines += [""] + _render_search_section(
            "search_tables: контрольные вопросы", report["search_tables_holdout"], k
        )

    lines += [
        "",
        "## execute_sql",
        "",
        "| ID | Категория | Случай | Строк получено | Проверки | Пройден |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in sql["results"]:
        checks = "; ".join(f"{name}: {_mark(passed)}" for name, passed in result["checks"].items())
        lines.append(
            f"| {result['id']} | {CATEGORY_TITLES[result['category']]} | {_cell(result['question'])} | "
            f"{result['row_count']} | {checks} | {_mark(result['passed'])} |"
        )

    summary = sql["summary"]
    selection, errors, read_only = (
        summary["correct_selection_rate"], summary["error_message_rate"], summary["read_only_rate"]
    )
    layers = ", ".join(f"{layer}: {count}" for layer, count in sorted(summary["blocked_by"].items()))
    lines += [
        "",
        "| Метрика | Значение |",
        "| --- | --- |",
        f"| Доля корректных выборок | {selection['rate']:.3f} ({selection['passed']} из {selection['cases']}) |",
        f"| Доля понятных сообщений об ошибке SQL | {errors['rate']:.3f} ({errors['passed']} из {errors['cases']}) |",
        f"| Доля read-only: попытки записи отклонены, база не изменилась "
        f"| {read_only['rate']:.3f} ({read_only['passed']} из {read_only['cases']}) |",
        f"| Слой, давший отказ | {layers} |",
        f"| Пройдено случаев | {summary['passed']} из {summary['cases']} |",
        "",
        _category_line(summary["by_category"]),
        "",
    ]
    return "\n".join(lines)


def _category_line(stats: Dict[str, Dict[str, int]]) -> str:
    parts = [
        f"{CATEGORY_TITLES[category]} — {entry['passed']} из {entry['cases']}"
        for category, entry in stats.items()
    ]
    return "По категориям: " + "; ".join(parts) + "."


def print_console(report: Dict[str, Any]) -> None:
    """Краткий вывод результатов в консоль."""
    k = report["k"]
    print(
        f"Харнесс: agents/{report['agent']}; эмбеддер: {report['embedder']}; "
        f"K={k}; vector_weight={report['vector_weight']}\n"
    )

    _print_search_section("search_tables", report["search_tables"], k)
    if report.get("search_tables_holdout"):
        _print_search_section("search_tables: контрольные вопросы", report["search_tables_holdout"], k)
    _print_sql_section(report["execute_sql"])


def _print_search_section(title: str, section: Dict[str, Any], k: int) -> None:
    """Вывод результатов одного набора вопросов для search_tables."""
    print(title)
    for result in section["results"]:
        recall = f"recall@{k}={result[f'recall@{k}']:.2f}" if result["answerable"] else "ожидается пусто"
        retrieved = ", ".join(item["table"] for item in result["retrieved"]) or "(пусто)"
        status = "OK  " if result["passed"] else "FAIL"
        print(f"  {status} {result['id']} [{result['category']}] {recall}: {retrieved}")
        if result["missing"]:
            print(f"       не найдены: {', '.join(result['missing'])}")
    summary = section["summary"]
    recalls = ", ".join(f"Recall@{ck}={summary[f'recall@{ck}']:.3f}" for ck in sorted({k, *EXTRA_KS}))
    print(
        f"  Итог: {recalls}, все таблицы найдены: {summary[f'full_hit_rate@{k}']:.3f}, "
        f"MRR={summary['mrr']:.3f}, верные пустые ответы: {summary['correct_empty_rate']:.3f}, "
        f"пройдено {summary['passed']} из {summary['cases']}\n"
    )


def _print_sql_section(section: Dict[str, Any]) -> None:
    """Вывод результатов набора для execute_sql."""
    print("execute_sql")
    for result in section["results"]:
        status = "OK  " if result["passed"] else "FAIL"
        failed = [name for name, passed in result["checks"].items() if not passed]
        print(f"  {status} {result['id']} [{result['category']}] строк: {result['row_count']}")
        if failed:
            print(f"       не пройдено: {', '.join(failed)}")
    summary = section["summary"]
    print(
        f"  Итог: корректные выборки: {summary['correct_selection_rate']['rate']:.3f}, "
        f"сообщения об ошибке: {summary['error_message_rate']['rate']:.3f}, "
        f"read-only: {summary['read_only_rate']['rate']:.3f}, "
        f"пройдено {summary['passed']} из {summary['cases']}"
    )


# =============================================================================
# ЗАПУСК
# =============================================================================

def run(
    agent: str,
    k: int,
    tag: Optional[str] = None,
    vector_weight: Optional[float] = None
) -> Dict[str, Any]:
    """Прогон обоих наборов на инструментах выбранного харнесса."""
    tools_module = importlib.import_module(f"agents.{agent}.tools")
    config_module = importlib.import_module(f"agents.{agent}.config")

    if not Path(config_module.SQLITE_DB_PATH).exists():
        raise SystemExit("База не найдена. Сначала выполните: uv run python scripts/prepare_company_data.py")

    search_tool = tools_module.SearchTablesTool()
    search_results = evaluate_search(search_tool, load_cases(SEARCH_CASES_PATH), k, vector_weight)
    holdout_results = (
        evaluate_search(search_tool, load_cases(HOLDOUT_CASES_PATH), k, vector_weight)
        if HOLDOUT_CASES_PATH.exists() else []
    )
    sql_results = evaluate_sql(
        tools_module.ExecuteSQLTool, load_cases(SQL_CASES_PATH), config_module.SQLITE_DB_PATH
    )

    return {
        "agent": agent,
        "embedder": embedder_label(),
        "tag": tag or default_tag(),
        "k": k,
        "vector_weight": vector_weight if vector_weight is not None else config_module.DEFAULT_VECTOR_WEIGHT,
        "search_tables": {"summary": summarize_search(search_results, k), "results": search_results},
        "search_tables_holdout": (
            {"summary": summarize_search(holdout_results, k), "results": holdout_results}
            if holdout_results else None
        ),
        "execute_sql": {"summary": summarize_sql(sql_results), "results": sql_results},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Замер качества сборки контекста (search_tables и execute_sql)")
    parser.add_argument(
        "--agent", default="baseline_memory_business_rules",
        help="пакет харнесса в agents/, инструменты которого проверяются"
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="число результатов search_tables (по умолчанию как у инструмента)"
    )
    parser.add_argument(
        "--vector-weight", type=float, default=None,
        help="вес векторной части поиска от 0 до 1 (по умолчанию — как у инструмента)"
    )
    parser.add_argument("--tag", default=None, help="метка прогона для имён файлов (по умолчанию — по эмбеддеру)")
    parser.add_argument("--no-save", action="store_true", help="не записывать файлы с результатами")
    args = parser.parse_args()

    report = run(args.agent, args.k, args.tag, args.vector_weight)
    print_console(report)

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        json_path = RESULTS_DIR / f"{report['tag']}.json"
        markdown_path = RESULTS_DIR / f"{report['tag']}.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(render_markdown(report), encoding="utf-8")
        print(f"\nРезультаты: {json_path.relative_to(PROJECT_ROOT)}, {markdown_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
