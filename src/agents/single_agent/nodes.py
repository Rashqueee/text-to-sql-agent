"""One SQL Agent node handles the initial candidate and requested revisions."""

from __future__ import annotations

from typing import Any

from agents.common.nodes import invoke_model, is_duplicate_candidate, revision_messages
from agents.common.parsing import sql_text
from agents.common.prompts import context
from agents.common.state import candidate_update
from .prompts import SINGLE_AGENT_PROMPT
from .state import SingleAgentState


def single_agent_node(state: SingleAgentState, *, model: Any) -> dict[str, Any]:
    revising = state["candidate_count"] > 0
    base = context(state)
    payload = revision_messages(base, state, is_refiner=False) if revising else base
    response, update = invoke_model(
        model,
        state,
        "single.revise" if revising else "single.initial",
        SINGLE_AGENT_PROMPT,
        payload,
    )
    if response is None:
        return update
    sql = sql_text(response)
    if revising and is_duplicate_candidate(state, sql):
        return {
            **update,
            "stop_reason": "duplicate_revision",
            "failure_detail": "Model repeated a previously failed SQL candidate",
        }
    return {**update, **candidate_update(state, sql, "single_agent")}
