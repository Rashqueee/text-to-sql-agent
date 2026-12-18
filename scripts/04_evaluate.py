"""Evaluate final SQL against BIRD references and collect SQL metrics."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any

import psycopg2
from pglast.parser import ParseError, parse_sql_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import DATA_ROOT, EVALUATION_TIMEOUT_MS, RESULTS_ROOT, SCENARIOS, experiment_manifest
from database import read_only_connection, set_statement_timeout

WARMUP_RUNS = 2
MEASURED_ROUNDS = 20


def freeze(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(freeze(item) for item in value))
    if isinstance(value, dict):
        return ("mapping", tuple(sorted((str(key), freeze(item)) for key, item in value.items())))
    if isinstance(value, memoryview):
        return bytes(value)
    if isinstance(value, (float, Decimal)) and math.isnan(value):
        return ("nan",)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, bytes, int, float, Decimal, bool)) or value is None:
        return value
    return (type(value).__name__, str(value))


def execute_rows(sql: str) -> list[tuple[Any, ...]]:
    rows = []
    with read_only_connection() as connection:
        set_statement_timeout(connection, EVALUATION_TIMEOUT_MS)
        with connection.cursor(name="evaluation_rows") as cursor:
            cursor.execute(sql)
            while batch := cursor.fetchmany(1000):
                rows.extend(tuple(freeze(value) for value in row) for row in batch)
    return rows


def result_set(rows: list[tuple[Any, ...]]) -> set[tuple[Any, ...]]:
    return set(rows)


def _without_positions(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_positions(item) for key, item in value.items()
                if key not in {"location", "stmt_location", "stmt_len", "length"}}
    if isinstance(value, list):
        return [_without_positions(item) for item in value]
    return value


def exact_match(predicted_sql: str | None, gold_sql: str) -> int:
    if not predicted_sql:
        return 0
    try:
        predicted = _without_positions(json.loads(parse_sql_json(predicted_sql)))
        gold = _without_positions(json.loads(parse_sql_json(gold_sql)))
    except (ValueError, TypeError, ParseError):
        return 0
    return int(predicted == gold)


def soft_f1(predicted_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]]) -> float:
    """Apply BIRD's order-preserving, row-wise, column-order-insensitive calculation."""
    predicted = list(dict.fromkeys(predicted_rows))
    gold = list(dict.fromkeys(gold_rows))
    if not predicted and not gold:
        return 1.0

    matches, predicted_only, gold_only = [], [], []
    for index, gold_row in enumerate(gold):
        if index >= len(predicted):
            matches.append(0.0)
            gold_only.append(1.0)
            continue
        pred_row = predicted[index]
        width = len(gold_row)
        if not width:
            matches.append(0.0)
            predicted_only.append(1.0 if pred_row else 0.0)
            gold_only.append(0.0)
            continue
        match_count = sum(value in gold_row for value in pred_row)
        pred_count = sum(value not in gold_row for value in pred_row)
        gold_count = sum(value not in pred_row for value in gold_row)
        matches.append(match_count / width)
        predicted_only.append(pred_count / width)
        gold_only.append(gold_count / width)
    for _ in range(max(0, len(predicted) - len(gold))):
        matches.append(0.0)
        predicted_only.append(1.0)
        gold_only.append(0.0)

    true_positive = sum(matches)
    false_positive = sum(predicted_only)
    false_negative = sum(gold_only)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
    return (2 * precision * recall / (precision + recall)
            if precision + recall else 0.0)


def _fetch_timed(connection: Any, sql: str) -> float:
    started = time.perf_counter()
    with connection.cursor(name="rves_rows") as cursor:
        cursor.execute(sql)
        while cursor.fetchmany(1000):
            pass
    return time.perf_counter() - started


def rves_score(gold_sql: str, predicted_sql: str, ex: int) -> tuple[float | None, float | None, float | None]:
    if not ex:
        return 0.0, None, None
    gold_times, predicted_times = [], []
    with read_only_connection() as connection:
        set_statement_timeout(connection, EVALUATION_TIMEOUT_MS)
        for _ in range(WARMUP_RUNS):
            _fetch_timed(connection, gold_sql)
            _fetch_timed(connection, predicted_sql)
        for index in range(MEASURED_ROUNDS):
            first, second = ((gold_sql, predicted_sql) if index % 2 == 0
                             else (predicted_sql, gold_sql))
            first_time = _fetch_timed(connection, first)
            second_time = _fetch_timed(connection, second)
            if index % 2 == 0:
                gold_times.append(first_time)
                predicted_times.append(second_time)
            else:
                predicted_times.append(first_time)
                gold_times.append(second_time)
    ratio = median(gold_times) / median(predicted_times) if median(predicted_times) else float("inf")
    if ratio >= 2:
        score = 1.25
    elif ratio >= 1:
        score = 1.0
    elif ratio >= 0.5:
        score = 0.75
    elif ratio >= 0.25:
        score = 0.5
    else:
        score = 0.25
    return score, median(gold_times), median(predicted_times)


def evaluate_case(predicted_sql: str | None, gold_sql: str, gold_rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    try:
        if predicted_sql is None:
            pred_rows = []
            ex = 0
            valid_sql = 0
            execution_status = "no_final_sql"
        else:
            pred_rows = execute_rows(predicted_sql)
            ex = int(result_set(pred_rows) == result_set(gold_rows))
            valid_sql = 1
            execution_status = "evaluated"
    except psycopg2.errors.QueryCanceled as exc:
        pred_rows = []
        ex = 0
        valid_sql = 0
        execution_status = "prediction_error"
        error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:300]
    except (psycopg2.OperationalError, OSError, RuntimeError) as exc:
        return {
            "exact_match": None, "ex": None, "soft_f1": None, "r_ves": None,
            "valid_sql": None, "status": "infrastructure_error",
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:300],
            "rves_status": "unavailable", "rves_error": "prediction execution unavailable",
            "gold_median_seconds": None, "predicted_median_seconds": None,
        }
    except (psycopg2.Error, ValueError, TypeError) as exc:
        pred_rows = []
        ex = 0
        valid_sql = 0
        execution_status = "prediction_error"
        error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:300]
    else:
        error = None

    em = exact_match(predicted_sql, gold_sql)
    if execution_status == "prediction_error":
        f1 = 0.0
    elif execution_status == "no_final_sql":
        f1 = 0.0
    else:
        f1 = soft_f1(pred_rows, gold_rows)
    try:
        score, gold_ms, pred_ms = rves_score(gold_sql, predicted_sql or "", ex)
        if score is None:
            rves_status, rves_error = "unavailable", "no final SQL"
        elif not ex:
            rves_status, rves_error = "not_applicable", "BIRD assigns R-VES = 0 when EX = 0"
        else:
            rves_status, rves_error = "measured", None
    except (psycopg2.Error, OSError, RuntimeError) as exc:
        score, gold_ms, pred_ms = (0.0, None, None) if ex == 0 else (None, None, None)
        rves_status, rves_error = "infrastructure_error", f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:300]

    return {
        "exact_match": em, "ex": ex, "soft_f1": f1, "r_ves": score,
        "valid_sql": valid_sql, "status": execution_status, "error": error,
        "rves_status": rves_status, "rves_error": rves_error,
        "gold_median_seconds": gold_ms, "predicted_median_seconds": pred_ms,
    }


def _resolve_scenarios(scenarios: list[str] | None) -> list[str]:
    if scenarios is None:
        return list(SCENARIOS)
    resolved: list[str] = []
    seen: set[str] = set()
    for item in scenarios:
        name = item.strip().upper()
        if name not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {item}")
        if name not in seen:
            resolved.append(name)
            seen.add(name)
    return resolved


def main(scenarios: list[str] | None = None) -> int:
    selected = _resolve_scenarios(scenarios)
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    run_id = json.loads((RESULTS_ROOT / "latest_run.json").read_text(encoding="utf-8"))["run_id"]
    root = RESULTS_ROOT / run_id
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding="utf-8")) != experiment_manifest():
        raise RuntimeError("The selected run does not match the active experiment manifest.")
    completed = 0
    for case in cases:
        question_id = case["question_id"]
        pending = [scenario for scenario in selected
                   if (root / "records" / scenario / f"{question_id}.json").is_file()
                   and not (root / "evaluations" / scenario / f"{question_id}.json").is_file()]
        if not pending:
            continue
        try:
            gold_rows = execute_rows(case["SQL"])
        except (psycopg2.Error, OSError, RuntimeError) as exc:
            for scenario in pending:
                write_evaluation(root, scenario, question_id, {
                    "exact_match": None, "ex": None, "soft_f1": None, "r_ves": None,
                    "valid_sql": None, "status": "gold_or_infrastructure_error",
                    "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:300],
                    "rves_status": "unavailable", "rves_error": "gold execution failed",
                    "gold_median_seconds": None, "predicted_median_seconds": None,
                })
                completed += 1
            continue
        for scenario in pending:
            record = json.loads((root / "records" / scenario / f"{question_id}.json").read_text(encoding="utf-8"))
            outcome = evaluate_case(record.get("final_sql"), case["SQL"], gold_rows)
            write_evaluation(root, scenario, question_id, outcome)
            completed += 1
    return completed


def write_evaluation(root: Path, scenario: str, question_id: int, outcome: dict[str, Any]) -> None:
    target = root / "evaluations" / scenario / f"{question_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"scenario": scenario, "question_id": question_id, **outcome},
                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate completed candidate SQL records")
    parser.add_argument("--scenarios", nargs="+", default=None, help="Subset of scenarios to evaluate, e.g. A B")
    print(f"Evaluation complete: {main(parser.parse_args().scenarios)} new records")
