"""Compile and run the execution-driven three-agent graph."""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Mapping

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.common.nodes import execution_node, route_execution
from config import DEFAULT_MODEL_ID
from llm import create_model
from .nodes import decomposer_node, refiner_node, selector_node
from .state import MultiAgentState, initial_state


def build_multi_agent_graph(model: BaseChatModel) -> Any:
    builder = StateGraph(MultiAgentState)
    builder.add_node("selector", partial(selector_node, model=model))
    builder.add_node("decomposer", partial(decomposer_node, model=model))
    builder.add_node("refiner", partial(refiner_node, model=model))
    builder.add_node("execute_tool", execution_node)
    builder.add_edge(START, "selector")
    builder.add_conditional_edges(
        "selector",
        lambda state: "end" if state["stop_reason"] else "decomposer",
        {"end": END, "decomposer": "decomposer"},
    )
    builder.add_conditional_edges(
        "decomposer",
        lambda state: "end" if state["stop_reason"] else "execute_tool",
        {"end": END, "execute_tool": "execute_tool"},
    )
    builder.add_conditional_edges(
        "refiner",
        lambda state: "end" if state["stop_reason"] else "execute_tool",
        {"end": END, "execute_tool": "execute_tool"},
    )
    builder.add_conditional_edges(
        "execute_tool",
        route_execution,
        {
            "revise": "refiner",
            "execution_passed": END,
            "retry_limit": END,
            "database_unavailable": END,
            "invalid_tool_result": END
        }
    )
    return builder.compile()


def run_multi_agent(instance: Mapping[str, Any], model_id: str = DEFAULT_MODEL_ID,
                    model: BaseChatModel | None = None, graph: Any | None = None,
                    schema_catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    state = initial_state(instance, schema_catalog)
    active_graph = None if state["stop_reason"] else graph or build_multi_agent_graph(model or create_model(model_id))
    started = time.perf_counter()
    completed = state
    if active_graph is not None:
        try:
            for snapshot in active_graph.stream(state, config={"recursion_limit": 96}, stream_mode="values"):
                completed = snapshot
        except Exception as exc:
            history = completed["candidate_history"]
            completed = {
                **completed, "stop_reason": "graph_error",
                "failure_detail": f"{type(exc).__name__}: graph execution failed",
                "final_sql": (history[-1]["sql"] if history and
                              history[-1]["execution_status"] not in (None, "connection_error") else None),
            }
    usages = completed["usage_trace"]
    known_tokens = (len(usages) == completed["model_calls"] and
                    all(isinstance(item.get("total_tokens"), int) for item in usages))
    return {
        "question_id": completed["question_id"], "db_id": completed["db_id"],
        "model_id": model_id, "final_sql": completed["final_sql"],
        "execution_status": completed["execution_status"],
        "execution_feedback": completed["execution_feedback"],
        "revision_trigger": completed["revision_trigger"],
        "failure_detail": completed.get("failure_detail"),
        "candidate_count": completed["candidate_count"],
        "retry_count": completed["retry_count"],
        "candidate_history": completed["candidate_history"],
        "stop_reason": completed["stop_reason"],
        "model_calls": completed["model_calls"],
        "latency_seconds": round(time.perf_counter() - started, 3),
        "usage_trace": usages, "tool_trace": completed["tool_trace"],
        "total_tokens": sum(item["total_tokens"] for item in usages) if known_tokens else None,
        "selected_schema": completed["selected_schema"],
        "schema_focus": completed["schema_focus"],
        "schema_rationale": completed["schema_rationale"],
        "sub_questions": completed["sub_questions"],
        "sub_sqls": completed["sub_sqls"],
    }
