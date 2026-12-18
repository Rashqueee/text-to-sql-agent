"""Multi-agent state extends the shared execution contract."""

from __future__ import annotations

from typing import Any, Mapping

from agents.common.state import PipelineState, initial_state as shared_initial_state


class MultiAgentState(PipelineState):
    schema_focus: dict[str, Any] | None
    schema_rationale: str | None
    sub_questions: list[str]
    sub_sqls: list[str]


def initial_state(instance: Mapping[str, Any], schema_catalog: dict[str, Any] | None = None) -> MultiAgentState:
    return {**shared_initial_state(instance, schema_catalog), "schema_focus": None,
            "schema_rationale": None, "sub_questions": [], "sub_sqls": []}
