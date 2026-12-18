"""Summarize twelve-scenario results and paired metric differences."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import (
    ARCHITECTURE_PAIRS,
    DATA_ROOT,
    EVIDENCE_PAIRS,
    METRIC_FIELDS,
    MODEL_PAIRS,
    RESULTS_ROOT,
    SCENARIOS,
    experiment_manifest,
)


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"known": len(values), "mean": round(mean(values), 4) if values else None,
            "median": round(median(values), 4) if values else None,
            "p95": round(ordered[math.ceil(.95 * len(values)) - 1], 4) if values else None}


def summarize(rows: list[dict]) -> dict:
    result = {"count": len(rows), "stop_reasons": dict(Counter(row["stop_reason"] for row in rows))}
    for metric in METRIC_FIELDS:
        values = [row[metric] for row in rows if row.get(metric) is not None]
        result[metric] = stats(values) if metric in {
            "latency_seconds", "total_tokens", "model_calls"
        } else {
            "known": len(values),
            "mean": round(mean(values), 4) if values else None,
            "sum": round(sum(values), 4) if values else None,
        }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _delta(left: dict, right: dict, field: str):
    a, b = left.get(field), right.get(field)
    return round(b - a, 6) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def _paired_rows(cases: list[dict], by_key: dict, left_name: str, right_name: str,
                 pair_kind: str) -> list[dict]:
    rows = []
    for case in cases:
        question_id = case["question_id"]
        left, right = by_key[(left_name, question_id)], by_key[(right_name, question_id)]
        row = {"pair": f"{left_name}-{right_name}", "pair_kind": pair_kind,
               "question_id": question_id, "db_id": case["db_id"],
               "difficulty": case["difficulty"]}
        for field in METRIC_FIELDS:
            row[f"left_{field}"] = left.get(field)
            row[f"right_{field}"] = right.get(field)
            row[f"delta_{field}"] = _delta(left, right, field)
        rows.append(row)
    return rows


def main() -> Path:
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    run_id = json.loads((RESULTS_ROOT / "latest_run.json").read_text(encoding="utf-8"))["run_id"]
    root = RESULTS_ROOT / run_id
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest != experiment_manifest():
        raise RuntimeError("Analysis requires a run matching the active experiment manifest.")
    by_key = {}
    for scenario in SCENARIOS:
        for case in cases:
            question_id = case["question_id"]
            record = json.loads((root / "records" / scenario / f"{question_id}.json").read_text(encoding="utf-8"))
            evaluation = json.loads((root / "evaluations" / scenario / f"{question_id}.json").read_text(encoding="utf-8"))
            by_key[(scenario, question_id)] = {**record, **evaluation}
    summaries = {scenario: summarize([by_key[(scenario, case["question_id"])] for case in cases])
                 for scenario in SCENARIOS}

    paired = []
    for kind, pairs in (("architecture", ARCHITECTURE_PAIRS), ("model", MODEL_PAIRS),
                        ("evidence", EVIDENCE_PAIRS)):
        eligible_cases = (cases if kind != "evidence" else
                          [case for case in cases if str(case.get("evidence") or "").strip()])
        for left, right in pairs:
            paired.extend(_paired_rows(eligible_cases, by_key, left, right, kind))

    paired_by_pair: dict[str, list[dict]] = {}
    for row in paired:
        paired_by_pair.setdefault(row["pair"], []).append(row)
    pair_summaries = {
        pair: {
            "pair_kind": rows[0]["pair_kind"],
            "paired_questions": len(rows),
            **{
                field: stats([item[f"delta_{field}"] for item in rows
                              if item[f"delta_{field}"] is not None])
                for field in METRIC_FIELDS
            },
        }
        for pair, rows in paired_by_pair.items()
    }

    groups = []
    for field in ("difficulty", "db_id"):
        for value in sorted({case[field] for case in cases}):
            for scenario in SCENARIOS:
                rows = [by_key[(scenario, case["question_id"])] for case in cases
                        if case[field] == value]
                summary = summarize(rows)
                groups.append({"dimension": field, "value": value, "scenario": scenario,
                               **{metric: summary[metric]["mean"] for metric in METRIC_FIELDS},
                               **{f"known_{metric}": summary[metric]["known"] for metric in METRIC_FIELDS}})

    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps({
            "analysis_counts": {
                "all_questions": len(cases),
                "questions_with_evidence": sum(
                    bool(str(case.get("evidence") or "").strip()) for case in cases
                ),
            },
            "scenario_design": {
                name: {"architecture": architecture, "model_id": model_id,
                       "evidence": include_evidence}
                for name, (architecture, model_id, include_evidence) in SCENARIOS.items()
            },
            "scenarios": summaries,
            "pairs": pair_summaries,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    scenario_rows = [{"scenario": name,
                      "architecture": SCENARIOS[name][0],
                      "model_id": SCENARIOS[name][1],
                      "evidence_mode": "with_evidence" if SCENARIOS[name][2] else "without_evidence",
                      "count": item["count"],
                      **{metric: item[metric]["mean"] for metric in METRIC_FIELDS},
                      **{f"known_{metric}": item[metric]["known"] for metric in METRIC_FIELDS}}
                     for name, item in summaries.items()]
    for filename, rows in (("scenarios.csv", scenario_rows), ("pairs.csv", paired),
                           ("groups.csv", groups)):
        write_csv(output / filename, rows)

    lines = ["# Experiment summary", "", "| Scenario | Architecture | Model | Evidence | " +
             " | ".join(METRIC_FIELDS) + " |",
             "|" + "|".join(["---"] * (len(METRIC_FIELDS) + 4)) + "|"]
    for name, item in summaries.items():
        architecture, model_id, include_evidence = SCENARIOS[name]
        evidence_mode = "with_evidence" if include_evidence else "without_evidence"
        lines.append("| " + " | ".join((name, architecture, model_id, evidence_mode)) + " | " + " | ".join(
            str(item[field]["mean"]) for field in METRIC_FIELDS) + " |")
    evidence_count = sum(bool(str(case.get("evidence") or "").strip()) for case in cases)
    lines += ["", "Pair deltas are right minus left. Counts report available paired observations.",
              f"Evidence comparisons include {evidence_count} questions with nonempty original evidence.",
              "", "| Pair | Comparison | Questions | " + " | ".join(METRIC_FIELDS) + " |",
              "|" + "|".join(["---"] * (len(METRIC_FIELDS) + 3)) + "|"]
    for pair, metrics in pair_summaries.items():
        lines.append("| " + " | ".join((pair, metrics["pair_kind"],
                                        str(metrics["paired_questions"]))) + " | " + " | ".join(
            str(metrics[field]["mean"]) for field in METRIC_FIELDS) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(f"Analysis: {main()}")
