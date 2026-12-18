"""Selector, Decomposer, and Refiner each make one model call per invocation."""

from __future__ import annotations

import json
from typing import Any

from agents.common.nodes import invoke_model, is_duplicate_candidate, revision_messages
from agents.common.parsing import parse_decomposition, parse_schema_focus, raw_preview, sql_text
from agents.common.prompts import context, prune_schema
from agents.common.state import candidate_update
from .prompts import DECOMPOSER_PROMPT, REFINER_PROMPT, SELECTOR_PROMPT
from .state import MultiAgentState


def selector_node(state: MultiAgentState, *, model: Any) -> dict[str, Any]:
    response, update = invoke_model(model, state, "selector", SELECTOR_PROMPT, context(state))
    if response is None:
        return update
    try:
        focus, rationale = parse_schema_focus(response.content)
    except (ValueError, TypeError, KeyError) as exc:
        detail = f"{exc} | raw={raw_preview(response.content)}"[:500]
        return {**update, "stop_reason": "invalid_model_output", "failure_detail": detail}
    return {**update, "schema_focus": focus, "schema_rationale": rationale}


def decomposer_node(state: MultiAgentState, *, model: Any) -> dict[str, Any]:
    pruned_catalog = prune_schema(state["selected_schema"], state["schema_focus"])
    text = (
        context(state, schema_catalog=pruned_catalog)
        + f"\nSchema focus: {json.dumps(state['schema_focus'], ensure_ascii=False)}"
        + f"\nSchema rationale: {state['schema_rationale']}"
    )
    response, update = invoke_model(model, state, "decomposer", DECOMPOSER_PROMPT, text)
    if response is None:
        return update
    try:
        questions, sqls, final_sql = parse_decomposition(response.content)
    except (ValueError, TypeError, KeyError) as exc:
        detail = f"{exc} | raw={raw_preview(response.content)}"[:500]
        return {**update, "stop_reason": "invalid_model_output", "failure_detail": detail}
    return {
        **update,
        "sub_questions": questions,
        "sub_sqls": sqls,
        **candidate_update(state, final_sql, "decomposer"),
    }


def refiner_node(state: MultiAgentState, *, model: Any) -> dict[str, Any]:
    base = (
        context(state)
        + f"\nSchema focus: {json.dumps(state['schema_focus'], ensure_ascii=False)}"
        + f"\nSchema rationale: {state['schema_rationale']}"
        + f"\nSub-questions: {json.dumps(state['sub_questions'], ensure_ascii=False)}"
        + f"\nSub-SQLs: {json.dumps(state['sub_sqls'], ensure_ascii=False)}"
    )
    messages = revision_messages(base, state, is_refiner=True)
    response, update = invoke_model(model, state, "refiner", REFINER_PROMPT, messages)
    if response is None:
        return update
    sql = sql_text(response)
    if is_duplicate_candidate(state, sql):
        return {
            **update,
            "stop_reason": "duplicate_revision",
            "failure_detail": "Model repeated a previously failed SQL candidate",
        }
    return {**update, **candidate_update(state, sql, "refiner")}
