"""Shared agent state and candidate history."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Mapping, TypedDict



class PipelineState(TypedDict):
    question_id: int
    db_id: str
    question: str
    evidence: str
    selected_schema: dict[str, Any] | None
    generated_sql: str | None
    final_sql: str | None
    candidate_history: list[dict[str, Any]]
    candidate_count: int
    retry_count: int
    execution_status: str | None
    execution_feedback: dict[str, Any] | None
    revision_trigger: str | None
    stop_reason: str | None
    failure_detail: str | None
    model_calls: int
    usage_trace: Annotated[list[dict[str, Any]], operator.add]
    tool_trace: Annotated[list[dict[str, Any]], operator.add]


def initial_state(instance: Mapping[str, Any], schema_catalog: dict[str, Any] | None = None) -> PipelineState:
    """Prepare the graph state from the question and cached catalog."""
    return {
        "question_id": int(instance["question_id"]), "db_id": str(instance["db_id"]),
        "question": str(instance["question"]), "evidence": str(instance["evidence"] or ""),
        "selected_schema": schema_catalog,
        "generated_sql": None, "final_sql": None,
        "candidate_history": [], "candidate_count": 0, "retry_count": 0,
        "execution_status": None, "execution_feedback": None,
        "revision_trigger": None,
        "stop_reason": None, "failure_detail": None,
        "model_calls": 0, "usage_trace": [], "tool_trace": [],
    }


def candidate_update(state: PipelineState, sql: str, creator: str) -> dict[str, Any]:
    """Register a candidate before the execution node runs."""
    index = state["candidate_count"]
    return {
        "generated_sql": sql, "candidate_count": index + 1, "retry_count": index,
        "candidate_history": [*state["candidate_history"], {
            "candidate_index": index, "sql": sql, "retry_count": index,
            "generated_by": creator, "execution_status": None,
            "error_code": None, "revision_trigger": None,
        }],
        "execution_status": None, "execution_feedback": None, "revision_trigger": None,
    }
