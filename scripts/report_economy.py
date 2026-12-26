"""
Генератор отчёта экономики и SVG-графика точки безубыточности (Чекпоинт 3).

Читает сырой JSONL-журнал runs.jsonl (схема §5 docs/TRACING_APPROACH.md),
тарифы evals/economy/tariffs.json, спецификации задач и (для S13/S14) файл
ручных вердиктов, после чего рассчитывает стоимость (раздельно LLM и эмбеддинги),
execution-proxy исходы, квантили p50/p90/p95 и сохраняет Markdown-отчёт.
"""

import argparse
import json
import math
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence
from xml.sax.saxutils import escape as xml_escape

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_INPUT_PATH = "evals/economy/runs.jsonl"
DEFAULT_TARIFFS_PATH = "evals/economy/tariffs.json"
DEFAULT_CASES_PATH = "evals/context/search_tables_cases.jsonl"
DEFAULT_MANUAL_VERDICTS_PATH = "evals/economy/manual_verdicts.json"

_DEDUPE_KEY_FIELDS = ("harness", "provider", "configured_model", "case_id", "repeat_idx")
_MANUAL_CASE_IDS = frozenset({"S13", "S14"})
_SPLIT_TABLE_CASE_IDS = frozenset({"S06", "S07"})
_SINGLE_JOIN_CASE_IDS = frozenset({"S08", "S09"})
_MODEL_FAILURE_STOP_REASONS = frozenset({"length_truncated", "empty_response", "agent_runtime"})
_RAW_MARKUP_MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<think>",
    "</think>",
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|im_end|>",
    "<tool_response>",
)
_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", flags=re.S)
_META_OBJECT_RE = re.compile(r"\b(sqlite_master|sqlite_schema|pragma_\w+)\b", flags=re.I)
_FROM_RE = re.compile(r"\bFROM\b", flags=re.I)
_SELECT_STAR_FROM_RE = re.compile(r"^SELECT\s+\*\s+FROM\b", flags=re.I)
_LIMIT_RE = re.compile(r"\bLIMIT\b", flags=re.I)

_DEFAULT_PALETTE = ("#2563eb", "#dc2626", "#7c3aed", "#d97706", "#0891b2")
_DEFAULT_SERVER_COLOR = "#059669"


class MissingManualVerdictError(KeyError):
    """Исключение при отсутствии ручного вердикта для completed-запуска S13 или S14."""


def quantile_linear(values: Sequence[float], q: float) -> float:
    """Вычисляет квантиль методом линейной интерполяции (inclusive, как numpy)."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def dedupe_runs(runs: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Возвращает последние записи по ключу дедупликации и полный список всех попыток."""
    latest_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    all_runs = list(runs)
    for run in all_runs:
        key = tuple(run[field] for field in _DEDUPE_KEY_FIELDS)
        # При --retry-transient последняя строка JSONL считается актуальной попыткой
        latest_by_key[key] = run
    return list(latest_by_key.values()), all_runs


def summarize_run(run: dict[str, Any], tariffs: dict[str, Any]) -> dict[str, Any]:
    """Агрегирует токены, стоимость (раздельно LLM и эмбеддинги), ретраи и полноту usage."""
    model = run["configured_model"]
    embedder = run["embedder"]
    llm_tariffs = tariffs["llm"]
    emb_tariffs = tariffs["embeddings"]
    if model not in llm_tariffs:
        raise KeyError(f"Missing LLM tariff for model '{model}'")
    if embedder not in emb_tariffs:
        raise KeyError(f"Missing embedding tariff for embedder '{embedder}'")

    llm_price = llm_tariffs[model]
    p_in = float(llm_price["p_in"])
    p_cached = float(llm_price["p_cached"])
    p_out = float(llm_price["p_out"])
    p_emb = float(emb_tariffs[embedder]["p_emb"])

    llm_calls = run.get("llm_calls") or []
    embedding_calls = run.get("embedding_calls") or []
    all_calls = list(llm_calls) + list(embedding_calls)

    has_ok_llm = any(c.get("status") == "ok" for c in llm_calls)
    # Предикат §6.2: failed-попытка эмбеддинга с usage_missing=True не портит полноту
    has_missing_usage = any(
        c.get("status") == "ok" and bool(c.get("usage_missing")) for c in all_calls
    )

    llm_input_tokens = 0
    llm_cached_input_tokens = 0
    llm_output_tokens = 0
    llm_reasoning_output_tokens = 0
    llm_cost_usd = 0.0

    for call in llm_calls:
        if call.get("usage_missing"):
            continue
        in_tok = int(call.get("input_tokens") or 0)
        cached_tok = int(call.get("cached_input_tokens") or 0)
        out_tok = int(call.get("output_tokens") or 0)
        reasoning_tok = int(call.get("reasoning_output_tokens") or 0)
        if cached_tok > in_tok or reasoning_tok > out_tok:
            warnings.warn(
                f"Anomalous token breakdown in run={run.get('run_id')} "
                f"seq={call.get('seq')} attempt={call.get('attempt')}: "
                f"cached={cached_tok}/{in_tok}, reasoning={reasoning_tok}/{out_tok}",
                UserWarning,
                stacklevel=2,
            )
        uncached_in = max(0, in_tok - cached_tok)
        llm_cost_usd += (
            uncached_in * p_in + cached_tok * p_cached + out_tok * p_out
        ) / 1_000_000.0
        llm_input_tokens += in_tok
        llm_cached_input_tokens += cached_tok
        llm_output_tokens += out_tok
        llm_reasoning_output_tokens += reasoning_tok

    embedding_input_tokens = 0
    emb_cost_usd = 0.0
    for call in embedding_calls:
        if call.get("usage_missing"):
            continue
        emb_in = int(call.get("input_tokens") or 0)
        embedding_input_tokens += emb_in
        emb_cost_usd += emb_in * p_emb / 1_000_000.0

    billable_llm_calls = [
        c for c in llm_calls if c.get("status") == "ok" or not c.get("usage_missing")
    ]
    provider_cost_complete = has_ok_llm and all(
        c.get("provider_cost_usd") is not None for c in billable_llm_calls
    )
    llm_provider_cost_usd: Optional[float] = (
        sum(float(c["provider_cost_usd"]) for c in billable_llm_calls)
        if provider_cost_complete
        else None
    )

    retry_count = sum(1 for c in all_calls if int(c.get("attempt") or 1) >= 2)
    llm_backoff_s = sum(float(c.get("backoff_s") or 0.0) for c in llm_calls)
    total_backoff_s = sum(float(c.get("backoff_s") or 0.0) for c in all_calls)
    wall_clock_s = float(run.get("wall_clock_s") or 0.0)
    # Паузы эмбеддингов не вычитаются: они могут перекрываться с другими потоками
    net_active_s = max(0.0, wall_clock_s - llm_backoff_s)

    return {
        "llm_input_tokens": llm_input_tokens,
        "llm_cached_input_tokens": llm_cached_input_tokens,
        "llm_output_tokens": llm_output_tokens,
        "llm_reasoning_output_tokens": llm_reasoning_output_tokens,
        "llm_total_tokens": llm_input_tokens + llm_output_tokens,
        "embedding_input_tokens": embedding_input_tokens,
        "llm_cost_usd": llm_cost_usd,
        "emb_cost_usd": emb_cost_usd,
        "run_cost_usd": llm_cost_usd + emb_cost_usd,
        "llm_provider_cost_usd": llm_provider_cost_usd,
        "provider_cost_complete": provider_cost_complete,
        "has_ok_llm": has_ok_llm,
        "has_missing_usage": has_missing_usage,
        "retry_count": retry_count,
        "llm_backoff_s": llm_backoff_s,
        "total_backoff_s": total_backoff_s,
        "net_active_s": net_active_s,
    }


def _strip_sql_comments(query: str) -> str:
    """Удаляет однострочные и блочные SQL-комментарии."""
    return _COMMENT_RE.sub("", query).strip()


def _query_mentions_table(clean_sql: str, table: str) -> bool:
    """Проверяет упоминание таблицы с границами идентификатора."""
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(table)}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, clean_sql, flags=re.I))


def _is_valid_data_query(query_rec: dict[str, Any], case_id: str) -> tuple[bool, str]:
    """Определяет, является ли SQL-запрос содержательным обращением к данным."""
    if not query_rec.get("success"):
        return False, ""
    clean = _strip_sql_comments(str(query_rec.get("query") or ""))
    if not clean:
        return False, ""
    is_meta = (
        clean.upper().startswith("PRAGMA")
        or bool(_META_OBJECT_RE.search(clean))
        or not _FROM_RE.search(clean)
    )
    is_preview_only = bool(_SELECT_STAR_FROM_RE.match(clean)) and bool(_LIMIT_RE.search(clean))
    result_count = int(query_rec.get("result_count") or 0)
    # По эталону execute_sql_cases.jsonl (Q05) на S06 у всех 17 менеджеров quota_met = 0
    is_valid = (not is_meta) and (not is_preview_only) and (result_count > 0 or case_id == "S06")
    return is_valid, clean


def evaluate_outcome(
    run: dict[str, Any],
    case_spec: dict[str, Any],
    manual_verdicts: dict[str, Any],
) -> tuple[bool, str]:
    """Оценивает исход запуска: execution proxy для S01–S12 и ручной вердикт для S13–S14."""
    status = run.get("status")
    if status != "completed":
        return False, str(run.get("stop_reason") or status or "not_completed")

    case_id = str(run["case_id"])
    execution = run.get("execution") or {}
    answer = str(execution.get("answer") or "")

    if case_id in _MANUAL_CASE_IDS:
        run_id = str(run["run_id"])
        verdict = manual_verdicts.get(run_id)
        if not isinstance(verdict, dict) or not isinstance(verdict.get("solved"), bool):
            raise MissingManualVerdictError(
                f"Missing manual verdict for completed {case_id} run '{run_id}'"
            )
        solved = verdict["solved"]
        note = str(verdict.get("note") or "").strip()
        if note:
            return solved, f"manual: {note}"
        return solved, "manual_solved" if solved else "manual_failed"

    if not answer.strip():
        return False, "empty_answer"
    for marker in _RAW_MARKUP_MARKERS:
        if marker in answer:
            return False, f"raw_markup:{marker}"

    valid_sqls: list[str] = []
    for query_rec in execution.get("sql_queries") or []:
        is_valid, clean_sql = _is_valid_data_query(query_rec, case_id)
        if is_valid:
            valid_sqls.append(clean_sql)

    if not valid_sqls:
        return False, "no_valid_data_query"

    candidate_sets: list[list[str]] = []
    expected = list(case_spec.get("expected_tables") or [])
    if expected:
        candidate_sets.append(expected)
    for alt in case_spec.get("alternatives") or []:
        alt_list = list(alt)
        if alt_list:
            candidate_sets.append(alt_list)

    if not candidate_sets:
        return False, "no_expected_tables"

    if case_id in _SPLIT_TABLE_CASE_IDS:
        matched = any(
            all(any(_query_mentions_table(sql, tbl) for sql in valid_sqls) for tbl in table_set)
            for table_set in candidate_sets
        )
        return (True, "proxy_ok") if matched else (False, "missing_required_tables")

    if case_id in _SINGLE_JOIN_CASE_IDS:
        matched = any(
            any(all(_query_mentions_table(sql, tbl) for tbl in table_set) for sql in valid_sqls)
            for table_set in candidate_sets
        )
        return (True, "proxy_ok") if matched else (False, "missing_required_join")

    matched = any(
        any(_query_mentions_table(sql, tbl) for tbl in table_set)
        for table_set in candidate_sets
        for sql in valid_sqls
    )
    return (True, "proxy_ok") if matched else (False, "wrong_tables")


def _nice_ceiling(value: float) -> float:
    """Подбирает аккуратную верхнюю границу оси для заданного максимума."""
    if value <= 0:
        return 100.0
    exp = math.floor(math.log10(value))
    scale = 10.0 ** exp
    normalized = value / scale
    for mult in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if normalized <= mult:
            return mult * scale
    return 10.0 * scale


def _format_axis_num(value: float) -> str:
    """Форматирует подпись деления оси кратко и без лишних нулей."""
    if abs(value) >= 1000:
        if value % 1000 == 0:
            return f"{int(value // 1000)}k"
        return f"{value / 1000:.1f}k"
    if value == int(value):
        return f"{int(value)}"
    return f"{value:.1f}"


def _format_usd_axis(value: float) -> str:
    """Форматирует денежную подпись оси Y."""
    if value == 0:
        return "$0"
    if value >= 1000:
        return f"${_format_axis_num(value)}"
    if value >= 10:
        return f"${value:.0f}"
    if value >= 1:
        return f"${value:.1f}"
    return f"${value:.2f}"


def render_breakeven_svg(series: dict[str, Any], output_path: Path) -> None:
    """Рисует SVG-график сравнения стоимости API и собственного сервера без matplotlib."""
    x_max = float(series["x_max"])
    if x_max <= 0:
        raise ValueError("series['x_max'] must be > 0")

    title = str(series.get("title") or "Breakeven analysis: API vs Self-hosted server")
    api_lines = list(series.get("api_lines") or [])
    server = series.get("server")
    expected_load = series.get("expected_load")

    y_candidates = [0.0]
    for line in api_lines:
        y_candidates.append(float(line["cost_per_task"]) * x_max)

    server_points: list[tuple[float, float]] = []
    server_segments: list[tuple[float, float, int]] = []
    if server is not None:
        fixed = float(server["fixed_monthly_usd"])
        var_cost = float(server.get("variable_per_task_usd") or 0.0)
        capacity = float(server.get("capacity_tasks_per_month") or 0.0)
        if capacity > 0:
            k = 1
            while True:
                seg_start = (k - 1) * capacity
                seg_end = min(k * capacity, x_max)
                server_segments.append((seg_start, seg_end, k))
                server_points.append((seg_start, k * fixed + var_cost * seg_start))
                server_points.append((seg_end, k * fixed + var_cost * seg_end))
                y_candidates.append(k * fixed + var_cost * seg_end)
                if seg_end >= x_max:
                    break
                k += 1
        else:
            server_segments.append((0.0, x_max, 1))
            server_points.append((0.0, fixed))
            server_points.append((x_max, fixed + var_cost * x_max))
            y_candidates.append(fixed + var_cost * x_max)

    y_scale = str(series.get("y_scale") or "linear").lower()
    if y_scale not in {"linear", "log"}:
        raise ValueError(f"Unsupported y_scale: {y_scale}")

    y_min = 0.0
    if y_scale == "log":
        y_min = float(series.get("y_min") or 0.5)
        if y_min <= 0:
            raise ValueError("series['y_min'] must be > 0 for log scale")
        peak_y = max([y_min * 10.0, *(v for v in y_candidates if v > 0)])
        y_max = 10.0 ** math.ceil(math.log10(peak_y * 1.15))
    else:
        y_max = _nice_ceiling(max(y_candidates) * 1.08)

    width = 960
    height = 560
    margin_left = 84
    margin_right = 76 if y_scale == "log" else 44
    margin_top = 64
    plot_w = width - margin_left - margin_right
    legend_rows = max(1, math.ceil((len(api_lines) + (1 if server else 0)) / 3))
    margin_bottom = 86 + legend_rows * 24
    plot_h = height - margin_top - margin_bottom

    def sx(x: float) -> float:
        return margin_left + (x / x_max) * plot_w

    if y_scale == "log":
        log_min = math.log10(y_min)
        log_max = math.log10(y_max)

        def sy(y: float) -> float:
            clamped = max(y_min, min(y_max, y))
            return margin_top + plot_h - ((math.log10(clamped) - log_min) / (log_max - log_min)) * plot_h
    else:

        def sy(y: float) -> float:
            return margin_top + plot_h - (y / y_max) * plot_h

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">'
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        (
            f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" '
            'font-size="18" font-weight="600" fill="#111827">'
            f"{xml_escape(title)}</text>"
        ),
    ]

    # Сетка и деления оси X
    n_ticks = 5
    for i in range(n_ticks + 1):
        frac = i / n_ticks
        xv = x_max * frac
        xp = sx(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{margin_top}" x2="{xp:.1f}" y2="{margin_top + plot_h}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{margin_top + plot_h + 20}" text-anchor="middle" '
            f'font-size="12" fill="#4b5563">{xml_escape(_format_axis_num(xv))}</text>'
        )

    # Сетка и деления оси Y (линейная или логарифмическая)
    if y_scale == "log":
        exp_start = math.floor(math.log10(y_min))
        exp_end = math.ceil(math.log10(y_max))
        major_ticks: list[float] = []
        if y_min < 10.0 ** math.ceil(math.log10(y_min)):
            major_ticks.append(y_min)
        for exp in range(exp_start, exp_end + 1):
            base = 10.0 ** exp
            if y_min <= base <= y_max and (not major_ticks or abs(base - major_ticks[-1]) > 1e-9):
                major_ticks.append(base)
            # Лёгкие промежуточные линии 2× и 5× внутри декады
            for mult in (2.0, 5.0):
                minor_v = base * mult
                if y_min < minor_v < y_max:
                    myp = sy(minor_v)
                    parts.append(
                        f'<line x1="{margin_left}" y1="{myp:.1f}" x2="{margin_left + plot_w}" '
                        f'y2="{myp:.1f}" stroke="#f3f4f6" stroke-width="1"/>'
                    )
        for yv in major_ticks:
            yp = sy(yv)
            parts.append(
                f'<line x1="{margin_left}" y1="{yp:.1f}" x2="{margin_left + plot_w}" y2="{yp:.1f}" '
                'stroke="#e5e7eb" stroke-width="1"/>'
            )
            label_txt = f"${yv:g}" if yv < 1 else _format_usd_axis(yv)
            parts.append(
                f'<text x="{margin_left - 10}" y="{yp + 4:.1f}" text-anchor="end" '
                f'font-size="12" fill="#4b5563">{xml_escape(label_txt)}</text>'
            )
    else:
        for i in range(n_ticks + 1):
            frac = i / n_ticks
            yv = y_max * frac
            yp = sy(yv)
            parts.append(
                f'<line x1="{margin_left}" y1="{yp:.1f}" x2="{margin_left + plot_w}" y2="{yp:.1f}" '
                'stroke="#e5e7eb" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{margin_left - 10}" y="{yp + 4:.1f}" text-anchor="end" '
                f'font-size="12" fill="#4b5563">{xml_escape(_format_usd_axis(yv))}</text>'
            )

    # Основные оси
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" '
        f'y2="{margin_top + plot_h}" stroke="#374151" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" '
        f'y2="{margin_top + plot_h}" stroke="#374151" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{margin_top + plot_h + 44}" '
        'text-anchor="middle" font-size="13" fill="#1f2937">Задач в месяц</text>'
    )
    y_axis_title = (
        "Стоимость, USD / мес (лог. шкала)" if y_scale == "log" else "Стоимость, USD / мес"
    )
    parts.append(
        f'<text x="22" y="{margin_top + plot_h / 2:.1f}" text-anchor="middle" '
        'font-size="13" fill="#1f2937" '
        f'transform="rotate(-90 22 {margin_top + plot_h / 2:.1f})">{y_axis_title}</text>'
    )

    # Вертикальные маркеры capacity и expected_load
    if server is not None:
        capacity = float(server.get("capacity_tasks_per_month") or 0.0)
        if 0 < capacity < x_max:
            cx = sx(capacity)
            parts.append(
                f'<line x1="{cx:.1f}" y1="{margin_top}" x2="{cx:.1f}" y2="{margin_top + plot_h}" '
                'stroke="#6b7280" stroke-width="1.2" stroke-dasharray="5,5"/>'
            )
            near_right = (margin_left + plot_w - cx) < 120
            cap_x = cx - 6 if near_right else cx + 6
            cap_anchor = "end" if near_right else "start"
            parts.append(
                f'<text x="{cap_x:.1f}" y="{margin_top + 14}" text-anchor="{cap_anchor}" '
                'font-size="11" fill="#4b5563">'
                f"Capacity: {xml_escape(_format_axis_num(capacity))}</text>"
            )

    if expected_load is not None:
        load_val = float(expected_load)
        if 0 < load_val <= x_max:
            lx = sx(load_val)
            parts.append(
                f'<line x1="{lx:.1f}" y1="{margin_top}" x2="{lx:.1f}" y2="{margin_top + plot_h}" '
                'stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6,4"/>'
            )
            near_left = (lx - margin_left) < 95
            load_x = lx + 6 if near_left else lx - 6
            load_anchor = "start" if near_left else "end"
            parts.append(
                f'<text x="{load_x:.1f}" y="{margin_top + 30}" text-anchor="{load_anchor}" '
                'font-size="11" fill="#b45309">'
                f"Load: {xml_escape(_format_axis_num(load_val))}</text>"
            )

    legend_items: list[tuple[str, str]] = []
    right_labels: list[tuple[float, str, str]] = []

    # Кривые API
    for idx, line in enumerate(api_lines):
        label = str(line["label"])
        cpt = float(line["cost_per_task"])
        color = str(line.get("color") or _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)])
        if y_scale == "log":
            if cpt <= 0:
                legend_items.append((label, color))
                continue
            x_start = y_min / cpt
            if x_start <= x_max:
                # Геометрическая сетка в начале + линейная до x_max для плавной логарифмической кривой
                sample_xs: list[float] = [x_start]
                log_x_start = math.log10(max(x_start, 1e-6))
                log_x_max = math.log10(x_max)
                for step in range(1, 60):
                    sample_xs.append(10.0 ** (log_x_start + (log_x_max - log_x_start) * step / 60))
                for step in range(1, 61):
                    xv = x_start + (x_max - x_start) * step / 60
                    sample_xs.append(xv)
                sample_xs = sorted({min(x_max, max(x_start, xv)) for xv in sample_xs})
                pts = " ".join(f"{sx(xv):.1f},{sy(cpt * xv):.1f}" for xv in sample_xs)
                parts.append(
                    f'<polyline points="{pts}" fill="none" stroke="{xml_escape(color)}" stroke-width="2.4"/>'
                )
                end_y = cpt * x_max
                right_labels.append((sy(end_y) + 4.0, _format_usd_axis(end_y), color))
        else:
            pts = f"{sx(0.0):.1f},{sy(0.0):.1f} {sx(x_max):.1f},{sy(cpt * x_max):.1f}"
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="{xml_escape(color)}" stroke-width="2.4"/>'
            )
        legend_items.append((label, color))

    # Кривая собственного сервера (ступенчатая при превышении capacity)
    if server is not None:
        s_label = str(server["label"])
        s_color = str(server.get("color") or _DEFAULT_SERVER_COLOR)
        pts = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in server_points)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{xml_escape(s_color)}" stroke-width="2.8"/>'
        )
        if y_scale == "log" and server_points:
            end_sy = server_points[-1][1]
            right_labels.append((sy(end_sy) + 4.0, _format_usd_axis(end_sy), s_color))
        legend_items.append((s_label, s_color))

        # Точки пересечения (breakeven) API с каждым сегментом сервера
        fixed = float(server["fixed_monthly_usd"])
        var_cost = float(server.get("variable_per_task_usd") or 0.0)
        for idx, line in enumerate(api_lines):
            cpt = float(line["cost_per_task"])
            if cpt <= var_cost:
                continue
            color = str(line.get("color") or _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)])
            for seg_start, seg_end, k in server_segments:
                x_be = (k * fixed) / (cpt - var_cost)
                in_seg = (seg_start <= x_be <= seg_end) if k == 1 else (seg_start < x_be <= seg_end)
                if in_seg and 0.0 <= x_be <= x_max:
                    y_be = cpt * x_be
                    bx = sx(x_be)
                    by = sy(y_be)
                    parts.append(
                        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.5" '
                        f'fill="#ffffff" stroke="{xml_escape(color)}" stroke-width="2.2"/>'
                    )
                    be_near_right = (margin_left + plot_w - bx) < 90
                    be_x = bx - 6 if be_near_right else bx + 6
                    be_anchor = "end" if be_near_right else "start"
                    parts.append(
                        f'<text x="{be_x:.1f}" y="{by - 6:.1f}" text-anchor="{be_anchor}" '
                        f'font-size="11" fill="{xml_escape(color)}">'
                        f"BE {xml_escape(_format_axis_num(x_be))}</text>"
                    )

    # Подписи значений на правом крае (с защитой от наложения)
    if right_labels:
        right_labels.sort(key=lambda item: item[0])
        prev_y = -1e9
        for y_pos, text_val, color in right_labels:
            adj_y = max(y_pos, prev_y + 14.0)
            prev_y = adj_y
            parts.append(
                f'<text x="{margin_left + plot_w + 6:.1f}" y="{adj_y:.1f}" '
                f'font-size="11" font-weight="600" fill="{xml_escape(color)}">'
                f"{xml_escape(text_val)}</text>"
            )

    # Легенда под областью графика (не перекрывает кривые)
    legend_top = margin_top + plot_h + 68
    col_w = plot_w / 3.0
    for idx, (label, color) in enumerate(legend_items):
        row = idx // 3
        col = idx % 3
        lx = margin_left + col * col_w
        ly = legend_top + row * 24
        parts.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 22:.1f}" y2="{ly:.1f}" '
            f'stroke="{xml_escape(color)}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{lx + 28:.1f}" y="{ly + 4:.1f}" font-size="12" fill="#1f2937">'
            f"{xml_escape(label)}</text>"
        )

    parts.append("</svg>")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _load_runs_jsonl(path: Path) -> list[dict[str, Any]]:
    """Читает JSONL-журнал запусков с проверкой синтаксиса каждой строки."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL line {line_no} in {path}: {exc.msg}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Corrupt JSONL line {line_no} in {path}: expected JSON object")
            records.append(rec)
    return records


def _load_cases_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Читает эталонные спецификации задач и индексирует их по id."""
    cases: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            cases[str(item["id"])] = item
    return cases


def _fmt_q_row(label: str, values: Sequence[float], digits: int = 2) -> str:
    """Форматирует строку таблицы квантилей p50 / p90 / p95 / min / max."""
    p50 = quantile_linear(values, 0.50)
    p90 = quantile_linear(values, 0.90)
    p95 = quantile_linear(values, 0.95)
    vmin = min(values)
    vmax = max(values)
    return (
        f"| {label} | {p50:.{digits}f} | {p90:.{digits}f} | "
        f"{p95:.{digits}f} | {vmin:.{digits}f} | {vmax:.{digits}f} |"
    )


def _fmt_q_int_row(label: str, values: Sequence[int]) -> str:
    """Форматирует строку квантилей для целочисленных счётчиков токенов."""
    fvals = [float(v) for v in values]
    return (
        f"| {label} | {quantile_linear(fvals, 0.50):.0f} | {quantile_linear(fvals, 0.90):.0f} | "
        f"{quantile_linear(fvals, 0.95):.0f} | {min(values)} | {max(values)} |"
    )


def _render_quantile_table(items: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> list[str]:
    """Строит Markdown-таблицу квантилей с раздельным выводом LLM и эмбеддингов."""
    n = len(items)
    if n == 0:
        return ["Нет подходящих запусков (N=0)."]

    lines = [
        f"Выборка: **N={n}** (одинаковая для времени, токенов и стоимости).",
        "",
        "| Метрика | p50 | p90 | p95 | min | max |",
        "|---|---:|---:|---:|---:|---:|",
        _fmt_q_row("wall_clock_s", [float(r["wall_clock_s"]) for r, _ in items], digits=2),
        _fmt_q_row("net_active_s", [s["net_active_s"] for _, s in items], digits=2),
        _fmt_q_int_row("llm_input_tokens", [s["llm_input_tokens"] for _, s in items]),
        _fmt_q_int_row("llm_cached_input_tokens", [s["llm_cached_input_tokens"] for _, s in items]),
        _fmt_q_int_row("llm_output_tokens", [s["llm_output_tokens"] for _, s in items]),
        _fmt_q_int_row("llm_total_tokens", [s["llm_total_tokens"] for _, s in items]),
        _fmt_q_int_row("embedding_input_tokens", [s["embedding_input_tokens"] for _, s in items]),
        _fmt_q_row("llm_cost_usd", [s["llm_cost_usd"] for _, s in items], digits=6),
        _fmt_q_row("emb_cost_usd", [s["emb_cost_usd"] for _, s in items], digits=6),
        _fmt_q_row("run_cost_usd", [s["run_cost_usd"] for _, s in items], digits=6),
    ]
    return lines


def _build_report_markdown(
    latest_runs: Sequence[dict[str, Any]],
    all_runs: Sequence[dict[str, Any]],
    tariffs: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    manual_verdicts: dict[str, Any],
) -> str:
    """Формирует итоговый Markdown-отчёт экономики."""
    parts: list[str] = [
        "# Отчёт экономики LLM-пайплайна (Чекпоинт 3)",
        "",
        f"- Тарифы обновлены: `{tariffs.get('updated_at', 'unknown')}` "
        f"(источник: {tariffs.get('source', 'n/a')}).",
        "- Для `S01–S12` статус `solved` является **execution proxy** "
        "(проверяет валидный непустой SQL-запрос к ожидаемым таблицам и отсутствие сырой разметки); "
        "для `S13`/`S14` используются ручные вердикты из `manual_verdicts.json`.",
        "- Разовая стоимость построения индекса LanceDB (59 описаний таблиц в "
        "`scripts/prepare_company_data.py`) учитывается отдельно от переменной стоимости запроса.",
        "- Токены и стоимость LLM (`llm_*`) и эмбеддингов (`emb_*`) приведены раздельно, "
        "а итоговая цена задачи равна `llm_cost_usd + emb_cost_usd`.",
        "",
    ]

    if not latest_runs:
        parts.append("Журнал пуст (0 запусков).")
        return "\n".join(parts) + "\n"

    all_summaries = [summarize_run(run, tariffs) for run in all_runs]
    latest_summaries = [summarize_run(run, tariffs) for run in latest_runs]

    grouped_latest: dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    grouped_all: dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    for run, summary in zip(latest_runs, latest_summaries):
        key = (run["harness"], run["provider"], run["configured_model"])
        grouped_latest[key].append((run, summary))
    for run, summary in zip(all_runs, all_summaries):
        key = (run["harness"], run["provider"], run["configured_model"])
        grouped_all[key].append((run, summary))

    parts.extend(
        [
            "## Сводка по моделям (все попытки из JSONL)",
            "",
            "| Модель | Embedder | Задачи (latest / all) | Решено | llm_cost_usd (sum) | emb_cost_usd (sum) | Total USD | cost_per_solved_task | LLM provider_cost_usd |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    model_details: list[str] = []
    for key in sorted(grouped_latest.keys()):
        harness, provider, model = key
        lat_items = grouped_latest[key]
        all_items = grouped_all[key]
        embedders = ", ".join(sorted({r["embedder"] for r, _ in all_items}))

        outcomes = [
            evaluate_outcome(run, cases[run["case_id"]], manual_verdicts)
            for run, _ in lat_items
        ]
        solved_count = sum(1 for ok, _ in outcomes if ok)

        total_llm_cost = sum(s["llm_cost_usd"] for _, s in all_items)
        total_emb_cost = sum(s["emb_cost_usd"] for _, s in all_items)
        total_cost = total_llm_cost + total_emb_cost
        any_missing_all = any(s["has_missing_usage"] for _, s in all_items)
        bound_suffix = " (lower bound)" if any_missing_all else ""

        if solved_count > 0:
            cpst = f"${total_cost / solved_count:.4f}{bound_suffix}"
        else:
            cpst = "N/A"

        ok_llm_all = [s for _, s in all_items if s["has_ok_llm"]]
        if ok_llm_all and all(s["provider_cost_complete"] for s in ok_llm_all):
            provider_cost_str = f"${sum(float(s['llm_provider_cost_usd']) for s in ok_llm_all):.4f}"
        else:
            complete_n = sum(1 for s in ok_llm_all if s["provider_cost_complete"])
            provider_cost_str = f"n/a ({complete_n}/{len(ok_llm_all)})"

        parts.append(
            f"| `{model}` ({provider}/{harness}) | `{embedders}` | "
            f"{len(lat_items)} / {len(all_items)} | {solved_count}/{len(lat_items)} | "
            f"${total_llm_cost:.4f} | ${total_emb_cost:.4f} | ${total_cost:.4f}{bound_suffix} | "
            f"{cpst} | {provider_cost_str} |"
        )

        # Основная выборка квантилей (§6.4): completed + limit_reached + модельные сбои
        primary_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        excluded_reasons: Counter[str] = Counter()
        for run, summary in lat_items:
            is_model_scope = (
                run["status"] in ("completed", "limit_reached")
                or run.get("stop_reason") in _MODEL_FAILURE_STOP_REASONS
            )
            if not is_model_scope:
                excluded_reasons[str(run.get("stop_reason") or run["status"])] += 1
            elif not summary["has_ok_llm"]:
                excluded_reasons["no_ok_llm"] += 1
            elif summary["has_missing_usage"]:
                excluded_reasons["missing_usage"] += 1
            else:
                primary_items.append((run, summary))

        solved_items = [
            (run, summary)
            for (run, summary), (ok, _) in zip(lat_items, outcomes)
            if ok and summary["has_ok_llm"] and not summary["has_missing_usage"]
        ]

        stop_counter = Counter(
            str(r.get("stop_reason") or "completed") for r, _ in lat_items
        )
        total_retries = sum(s["retry_count"] for _, s in all_items)
        total_llm_backoff = sum(s["llm_backoff_s"] for _, s in all_items)
        total_backoff = sum(s["total_backoff_s"] for _, s in all_items)
        missing_usage_count = sum(1 for _, s in lat_items if s["has_missing_usage"])

        stop_str = ", ".join(f"{k}: {v}" for k, v in sorted(stop_counter.items()))
        excl_str = (
            ", ".join(f"{k}: {v}" for k, v in sorted(excluded_reasons.items()))
            if excluded_reasons
            else "нет"
        )

        section: list[str] = [
            f"## Модель `{model}` (`{provider}` / `{harness}`)",
            "",
            f"- Исходы (`latest`): {stop_str}.",
            f"- Исключено из основной таблицы квантилей: {excl_str} "
            f"(запусков с `has_missing_usage`: {missing_usage_count}).",
            f"- Повторы и backoff (все попытки): `retry_count={total_retries}`, "
            f"`llm_backoff_s={total_llm_backoff:.2f}`, `total_backoff_s={total_backoff:.2f}`.",
            "",
            "### Основная таблица квантилей",
            "",
            *_render_quantile_table(primary_items),
            "",
            "### Дополнительная таблица квантилей (только `solved`, survivorship bias)",
            "",
            "Внимание: выборка включает только решённые задачи и подвержена **survivorship bias**.",
            "",
            *_render_quantile_table(solved_items),
            "",
        ]

        if solved_items:
            by_cat: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
            for run, summary in solved_items:
                by_cat[str(run.get("category") or "unknown")].append((run, summary))
            section.extend(
                [
                    "#### Разбивка `solved` по категориям (median [min–max])",
                    "",
                    "| Категория | N | wall_clock_s | llm_total_tokens | embedding_input_tokens | run_cost_usd |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for cat in ("typical", "complex", "edge", *sorted(k for k in by_cat if k not in {"typical", "complex", "edge"})):
                cat_items = by_cat.get(cat)
                if not cat_items:
                    continue
                wc = [float(r["wall_clock_s"]) for r, _ in cat_items]
                lt = [float(s["llm_total_tokens"]) for _, s in cat_items]
                et = [float(s["embedding_input_tokens"]) for _, s in cat_items]
                rc = [float(s["run_cost_usd"]) for _, s in cat_items]
                section.append(
                    f"| {cat} | {len(cat_items)} | "
                    f"{quantile_linear(wc, 0.5):.2f} [{min(wc):.2f}–{max(wc):.2f}] | "
                    f"{quantile_linear(lt, 0.5):.0f} [{int(min(lt))}–{int(max(lt))}] | "
                    f"{quantile_linear(et, 0.5):.0f} [{int(min(et))}–{int(max(et))}] | "
                    f"{quantile_linear(rc, 0.5):.6f} [{min(rc):.6f}–{max(rc):.6f}] |"
                )
            section.append("")

        model_details.extend(section)

    parts.append("")
    parts.extend(model_details)
    return "\n".join(parts).rstrip() + "\n"


def _build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов CLI."""
    parser = argparse.ArgumentParser(
        description="Build Markdown economy report from runs.jsonl and tariffs.json."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Path to runs.jsonl.")
    parser.add_argument("--tariffs", default=DEFAULT_TARIFFS_PATH, help="Path to tariffs.json.")
    parser.add_argument(
        "--cases",
        default=DEFAULT_CASES_PATH,
        help="Path to search_tables_cases.jsonl.",
    )
    parser.add_argument(
        "--manual-verdicts",
        default=DEFAULT_MANUAL_VERDICTS_PATH,
        help="Path to optional manual_verdicts.json for completed S13/S14 runs.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional output path to save the Markdown report.",
    )
    parser.add_argument(
        "--output-svg",
        default=None,
        help="Optional output path to save the linear-scale breakeven SVG chart.",
    )
    parser.add_argument(
        "--output-svg-log",
        default=None,
        help="Optional output path to save the log-Y breakeven SVG chart.",
    )
    return parser


def _build_default_breakeven_series(
    *,
    latest_runs: Sequence[dict[str, Any]],
    all_runs: Sequence[dict[str, Any]],
    tariffs: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    manual_verdicts: dict[str, dict[str, Any]],
    y_scale: str = "linear",
) -> dict[str, Any]:
    """Собирает данные для SVG-графика безубыточности (API vs 1× H100 PCIe 80GB Qwen4-35B-A3B-FP8)."""
    all_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in all_runs:
        all_by_model[str(run["configured_model"])].append(run)

    latest_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in latest_runs:
        latest_by_model[str(run["configured_model"])].append(run)

    model_colors = {
        "claude-sonnet-5-5": "#dc2626",
        "deepseek/deepseek-v4.1-flash": "#7c3aed",
        "qwen/qwen4-35b-a3b": "#2563eb",
        "gpt-6-luna": "#16a34a",
    }
    api_lines: list[dict[str, Any]] = []
    qwen_emb_per_solved = 0.000001

    for idx, model in enumerate(sorted(all_by_model)):
        all_summaries = [summarize_run(r, tariffs) for r in all_by_model[model]]
        total_cost = sum(s["run_cost_usd"] for s in all_summaries)
        total_emb_cost = sum(s["emb_cost_usd"] for s in all_summaries)
        solved_count = sum(
            1
            for r in latest_by_model.get(model, [])
            if evaluate_outcome(r, cases[r["case_id"]], manual_verdicts)[0]
        )
        if solved_count <= 0:
            continue
        cpt = total_cost / solved_count
        if model == "qwen/qwen4-35b-a3b":
            qwen_emb_per_solved = total_emb_cost / solved_count
        api_lines.append(
            {
                "label": f"{model} (API)",
                "cost_per_task": cpt,
                "color": model_colors.get(model, _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]),
            }
        )

    # Постоянные расходы: амортизация $1000 + колокейшн $150 + электричество простоя $43 + MLOps $600 = $1793/мес
    # Переменные расходы: активная электроэнергия GPU (~$0.000030) + внешний эмбеддер text-embedding-3-small
    title_suffix = " (лог. шкала Y)" if y_scale == "log" else " (линейная шкала Y)"
    series: dict[str, Any] = {
        "title": f"API vs собственный сервер Qwen4-35B-A3B-FP8 (1× H100 80GB){title_suffix}",
        "x_max": 80_000.0,
        "y_scale": y_scale,
        "expected_load": 500.0,
        "api_lines": api_lines,
        "server": {
            "label": "Сервер 1× H100 80GB (Qwen4-35B-A3B-FP8)",
            "fixed_monthly_usd": 1793.0,
            "variable_per_task_usd": 0.000030 + qwen_emb_per_solved,
            "capacity_tasks_per_month": 70_000.0,
            "color": "#111827",
        },
    }
    if y_scale == "log":
        series["y_min"] = 0.5
    return series


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Точка входа CLI для генерации Markdown-отчёта экономики."""
    args = _build_parser().parse_args(argv)

    input_path = Path(args.input)
    tariffs_path = Path(args.tariffs)
    cases_path = Path(args.cases)
    verdicts_path = Path(args.manual_verdicts)

    try:
        raw_runs = _load_runs_jsonl(input_path)
    except (OSError, ValueError) as exc:
        print(f"Error loading runs JSONL: {exc}", file=sys.stderr)
        return 1

    tariffs = json.loads(tariffs_path.read_text(encoding="utf-8"))
    cases = _load_cases_jsonl(cases_path)
    manual_verdicts = (
        json.loads(verdicts_path.read_text(encoding="utf-8"))
        if verdicts_path.exists()
        else {}
    )

    latest_runs, all_runs = dedupe_runs(raw_runs)

    # Проверяем наличие тарифов заранее до оценки исходов
    for run in all_runs:
        model = run["configured_model"]
        embedder = run["embedder"]
        if model not in tariffs["llm"]:
            print(f"Missing LLM tariff for model '{model}' in {tariffs_path}", file=sys.stderr)
            return 1
        if embedder not in tariffs["embeddings"]:
            print(
                f"Missing embedding tariff for embedder '{embedder}' in {tariffs_path}",
                file=sys.stderr,
            )
            return 1

    # Проверяем незаполненные ручные вердикты для completed-запусков S13/S14
    missing_stub: dict[str, dict[str, Any]] = {}
    for run in latest_runs:
        if run.get("status") == "completed" and run.get("case_id") in _MANUAL_CASE_IDS:
            run_id = str(run["run_id"])
            verdict = manual_verdicts.get(run_id)
            if not isinstance(verdict, dict) or not isinstance(verdict.get("solved"), bool):
                missing_stub[run_id] = {
                    "solved": None,
                    "note": "",
                    "case_id": run["case_id"],
                    "answer": (run.get("execution") or {}).get("answer", ""),
                }

    if missing_stub:
        print(
            "Missing manual verdicts for completed S13/S14 runs. "
            f"Fill {verdicts_path} using this JSON template:\n"
            + json.dumps(missing_stub, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        return 1

    report_md = _build_report_markdown(
        latest_runs=latest_runs,
        all_runs=all_runs,
        tariffs=tariffs,
        cases=cases,
        manual_verdicts=manual_verdicts,
    )

    if args.output_md:
        output_md_path = Path(args.output_md)
        output_md_path.parent.mkdir(parents=True, exist_ok=True)
        output_md_path.write_text(report_md, encoding="utf-8")

    if args.output_svg:
        series = _build_default_breakeven_series(
            latest_runs=latest_runs,
            all_runs=all_runs,
            tariffs=tariffs,
            cases=cases,
            manual_verdicts=manual_verdicts,
            y_scale="linear",
        )
        render_breakeven_svg(series, Path(args.output_svg))

    if args.output_svg_log:
        series_log = _build_default_breakeven_series(
            latest_runs=latest_runs,
            all_runs=all_runs,
            tariffs=tariffs,
            cases=cases,
            manual_verdicts=manual_verdicts,
            y_scale="log",
        )
        render_breakeven_svg(series_log, Path(args.output_svg_log))

    sys.stdout.write(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
