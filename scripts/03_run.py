"""Run the twelve Ollama experiment scenarios and save one result per question."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.multi_agent.graph import build_multi_agent_graph, run_multi_agent
from agents.single_agent.graph import build_single_agent_graph, run_single_agent
from config import DATA_ROOT, OLLAMA_PROVIDER, RESULTS_ROOT, SCENARIOS, experiment_manifest
from llm import create_model, warmup_model
from schema import read_cached_schema


INFRASTRUCTURE_STOP_REASONS = frozenset({"model_error", "database_unavailable"})
MAX_CONSECUTIVE_INFRA_ERRORS = 3


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_case(case: dict, scenario: str, model: object, graph: object) -> dict:
    architecture, model_id, include_evidence = SCENARIOS[scenario]
    failure = None
    try:
        catalog = read_cached_schema(case["db_id"])
    except Exception as exc:
        catalog = None
        failure = f"{type(exc).__name__}: {exc}"[:300]
    instance = {key: case[key] for key in ("question_id", "db_id", "question", "evidence")}
    if not include_evidence:
        instance["evidence"] = ""
    started_at = None
    latency_seconds = None
    if catalog is None:
        result = {**instance, "final_sql": None, "candidate_history": [], "candidate_count": 0,
                  "retry_count": 0, "stop_reason": "schema_error", "failure_detail": failure,
                  "model_calls": 0, "usage_trace": [], "tool_trace": [],
                  "execution_status": None, "revision_trigger": None}
        if architecture == "multi":
            result.update({"sub_questions": [], "sub_sqls": []})
    else:
        run_graph = run_single_agent if architecture == "single" else run_multi_agent
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        result = run_graph(instance, model_id=model_id, model=model, graph=graph,
                           schema_catalog=catalog)
        latency_seconds = round(time.perf_counter() - started, 3)
        result.pop("selected_schema", None)
    usage = result["usage_trace"]

    def tokens(field: str) -> int | None:
        values = [item.get(field) for item in usage]
        return (sum(values) if len(values) == result["model_calls"] and
                all(isinstance(value, int) for value in values) else None)

    result.update({
        "scenario": scenario, "architecture": architecture, "model_id": model_id,
        "provider": OLLAMA_PROVIDER,
        "evidence_mode": "with_evidence" if include_evidence else "without_evidence",
        "difficulty": case["difficulty"], "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": latency_seconds,
        "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens"),
        "total_tokens": tokens("total_tokens"),
    })
    return result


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


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{int(round(seconds))}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def print_status() -> dict[str, Any]:
    """Display per-scenario completion and summary metrics without calling Ollama."""
    latest = RESULTS_ROOT / "latest_run.json"
    if not latest.is_file():
        print("No active run found (results/latest_run.json does not exist).")
        return {"run_id": None, "records": 0, "evaluations": 0}
    run_id = json.loads(latest.read_text(encoding="utf-8"))["run_id"]
    root = RESULTS_ROOT / run_id
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    per_total = len(cases)
    total_target = per_total * len(SCENARIOS)
    total_records = 0
    total_evals = 0
    per_scenario: dict[str, dict[str, Any]] = {}

    for scenario, (architecture, model_id, include_evidence) in SCENARIOS.items():
        rec_dir = root / "records" / scenario
        eval_dir = root / "evaluations" / scenario
        rec_files = sorted(rec_dir.glob("*.json")) if rec_dir.is_dir() else []
        eval_files = list(eval_dir.glob("*.json")) if eval_dir.is_dir() else []
        latencies: list[float] = []
        stops: Counter[str] = Counter()
        for path in rec_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            stops[str(data.get("stop_reason") or "unknown")] += 1
            if isinstance(data.get("latency_seconds"), (int, float)):
                latencies.append(float(data["latency_seconds"]))
        rec_count = len(rec_files)
        eval_count = len(eval_files)
        total_records += rec_count
        total_evals += eval_count
        per_scenario[scenario] = {
            "architecture": architecture,
            "model_id": model_id,
            "evidence": include_evidence,
            "records": rec_count,
            "evaluations": eval_count,
            "avg_latency": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "stop_reasons": dict(stops),
        }

    rec_pct = (total_records / total_target * 100) if total_target else 0.0
    eval_pct = (total_evals / total_target * 100) if total_target else 0.0
    print(f"Run ID      : {run_id}")
    print(f"Records     : {total_records}/{total_target} ({rec_pct:.1f}%)")
    print(f"Evaluations : {total_evals}/{total_target} ({eval_pct:.1f}%)")
    print("Scenario | Arch   | Model            | Ev  | Records | Evals   | AvgLat | Stop Reasons")
    for scenario, info in per_scenario.items():
        ev_label = "yes" if info["evidence"] else "no "
        lat_label = f"{info['avg_latency']:.1f}s" if info["avg_latency"] is not None else "-"
        stops_label = ", ".join(f"{k}:{v}" for k, v in sorted(info["stop_reasons"].items())) or "-"
        print(
            f"{scenario:<8} | {info['architecture']:<6} | {info['model_id']:<16} | {ev_label} | "
            f"{info['records']:>3}/{per_total:<3} | {info['evaluations']:>3}/{per_total:<3} | "
            f"{lat_label:<6} | {stops_label}"
        )
    return {
        "run_id": run_id,
        "records": total_records,
        "evaluations": total_evals,
        "scenarios": per_scenario,
    }


def main(new_run: bool = False, scenarios: list[str] | None = None, limit: int | None = None) -> Path:
    selected = _resolve_scenarios(scenarios)
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be a positive integer")
    active_manifest = experiment_manifest()
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    latest = RESULTS_ROOT / "latest_run.json"
    if new_run or not latest.is_file():
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        root = RESULTS_ROOT / run_id
        root.mkdir(parents=True, exist_ok=True)
        save_json(latest, {"run_id": run_id})
        save_json(root / "manifest.json", active_manifest)
    else:
        root = RESULTS_ROOT / json.loads(latest.read_text(encoding="utf-8"))["run_id"]
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("The selected run has no experiment manifest. Start a new run with --new-run.")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != active_manifest:
            raise RuntimeError("The selected run configuration differs from the current design. Start a new run with --new-run.")
    infra_streak: list[Path] = []
    loaded_model_id: str | None = None
    remaining = limit
    for scenario in selected:
        architecture, model_id, _ = SCENARIOS[scenario]
        pending = [case for case in cases
                   if not (root / "records" / scenario / f"{case['question_id']}.json").is_file()]
        if not pending:
            continue
        if remaining is not None:
            if remaining <= 0:
                break
            batch = pending[:remaining]
        else:
            batch = pending
        if model_id != loaded_model_id:
            warmup_model(model_id)
            loaded_model_id = model_id
        model = create_model(model_id)
        graph = build_single_agent_graph(model) if architecture == "single" else build_multi_agent_graph(model)
        already_done = len(cases) - len(pending)
        batch_started = time.perf_counter()
        for number, case in enumerate(batch, 1):
            record = run_case(case, scenario, model, graph)
            target = root / "records" / scenario / f"{case['question_id']}.json"
            if record.get("stop_reason") in INFRASTRUCTURE_STOP_REASONS:
                if len(infra_streak) + 1 >= MAX_CONSECUTIVE_INFRA_ERRORS:
                    for stale_path in infra_streak:
                        stale_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Execution aborted after {MAX_CONSECUTIVE_INFRA_ERRORS} consecutive "
                        f"infrastructure errors ({scenario} question {case['question_id']}: "
                        f"{record.get('stop_reason')} - {record.get('failure_detail')})"
                    )
                save_json(target, record)
                infra_streak.append(target)
            else:
                infra_streak.clear()
                save_json(target, record)
            done_now = already_done + number
            pct = done_now / len(cases) * 100
            avg_s = (time.perf_counter() - batch_started) / number
            eta = _format_duration(avg_s * (len(batch) - number))
            lat = f"{record['latency_seconds']:.1f}s" if isinstance(record.get("latency_seconds"), (int, float)) else "-"
            print(f"{scenario} {done_now}/{len(cases)} ({pct:.1f}%) | qid={case['question_id']} | {record['stop_reason']} | {lat} | ETA {eta}", flush=True)
            if remaining is not None:
                remaining -= 1
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run or inspect the twelve Ollama experiment scenarios")
    parser.add_argument("--new-run", action="store_true")
    parser.add_argument("--scenarios", nargs="+", default=None, help="Subset of scenarios to run, e.g. A B")
    parser.add_argument("--limit", type=int, default=None, help="Maximum new questions to run in this invocation")
    parser.add_argument("--status", action="store_true", help="Show progress of the active run without calling Ollama")
    args = parser.parse_args()
    if args.status:
        print_status()
    else:
        print(f"Results: {main(new_run=args.new_run, scenarios=args.scenarios, limit=args.limit)}")
