"""Run one BIRD Mini-Dev question with a selected Ollama model and architecture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agents.multi_agent.graph import run_multi_agent
from agents.single_agent.graph import run_single_agent
from config import DATA_ROOT, DEFAULT_MODEL_ID, MODEL_IDS, OLLAMA_PROVIDER
from llm import create_model
from schema import read_cached_schema


def main(question_id: int, model_id: str, architecture: str, include_evidence: bool) -> None:
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    case = next((item for item in cases if item["question_id"] == question_id), None)
    if case is None:
        raise SystemExit(f"question_id {question_id} tidak ditemukan di BIRD Mini-Dev.")

    instance = {key: case[key] for key in ("question_id", "db_id", "question", "evidence")}
    if not include_evidence:
        instance["evidence"] = ""

    run_graph = run_single_agent if architecture == "single" else run_multi_agent
    result = run_graph(
        instance,
        model_id=model_id,
        model=create_model(model_id),
        schema_catalog=read_cached_schema(case["db_id"]),
    )
    print(json.dumps({
        "provider": OLLAMA_PROVIDER,
        "architecture": architecture,
        "model_id": model_id,
        "evidence_mode": "with_evidence" if include_evidence else "without_evidence",
        "question_id": question_id,
        "question": case["question"],
        "final_sql": result["final_sql"],
        "execution_status": result["execution_status"],
        "stop_reason": result["stop_reason"],
        "retry_count": result["retry_count"],
        "model_calls": result["model_calls"],
        "latency_seconds": result["latency_seconds"],
        "total_tokens": result["total_tokens"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one question through the Ollama endpoint.")
    parser.add_argument("--question-id", type=int, default=236)
    parser.add_argument("--model", choices=MODEL_IDS, default=DEFAULT_MODEL_ID)
    parser.add_argument("--architecture", choices=("single", "multi"), default="single")
    parser.add_argument("--without-evidence", action="store_true")
    args = parser.parse_args()
    main(args.question_id, args.model, args.architecture, not args.without_evidence)
