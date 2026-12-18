"""Shared model call, SQL execution tool, and graph routing."""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

import psycopg2
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage
from langchain.tools import tool
from config import CANDIDATE_TIMEOUT_MS, MAX_REVISIONS, PREVIEW_ROWS
from database import read_only_connection, set_statement_timeout

from .parsing import normalize_sql, usage
from .prompts import format_feedback
from .state import PipelineState


def invoke_model(model: Any, state: PipelineState, phase: str, system: str, context: str | list[BaseMessage]) -> tuple[Any | None, dict[str, Any]]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    conversation = context if isinstance(context, list) else [HumanMessage(content=context)]
    try:
        response = model.invoke([SystemMessage(content=system), *conversation])
    except Exception as exc:
        return None, {
            "stop_reason": "model_error", "failure_detail": f"{type(exc).__name__}: {exc}"[:300],
            "model_calls": state["model_calls"] + 1,
            "usage_trace": [{"phase": phase, "input_tokens": None, "output_tokens": None,
                            "total_tokens": None, "duration_ms": round((time.perf_counter()-started)*1000, 2),
                            "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
                            "error": type(exc).__name__}],
        }
    return response, {
        "model_calls": state["model_calls"] + 1,
        "usage_trace": [usage(response, phase, (time.perf_counter()-started)*1000, started_at, datetime.now(timezone.utc).isoformat())],
    }


def _display_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()[:120]
    return str(value)[:120]


@tool
def execute_tool(sql: str, db_id: str) -> dict[str, Any]:
    """Execute one SQL candidate in a read-only PostgreSQL transaction."""
    started = time.perf_counter()
    try:
        with read_only_connection() as connection:
            set_statement_timeout(connection, CANDIDATE_TIMEOUT_MS)
            with connection.cursor(name="agent_preview") as cursor:
                cursor.execute(sql)
                rows = cursor.fetchmany(PREVIEW_ROWS + 1)
                columns = [column.name for column in cursor.description]
        return {"status": "success", "columns": columns,
                "preview_rows": [dict(zip(columns, map(_display_value, row))) for row in rows[:PREVIEW_ROWS]],
                "preview_truncated": len(rows) > PREVIEW_ROWS,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2)}
    except psycopg2.errors.QueryCanceled as exc:
        status = "timeout"
        code = getattr(exc, "pgcode", None) or "57014"
        message = str(exc).splitlines()[0][:300]
    except (psycopg2.OperationalError, RuntimeError, OSError) as exc:
        status, code = "connection_error", getattr(exc, "pgcode", None) or "database_unavailable"
        message = str(exc).splitlines()[0][:300]
    except (psycopg2.Error, ValueError, TypeError) as exc:
        status = "timeout" if getattr(exc, "pgcode", None) == "57014" else "sql_error"
        code = getattr(exc, "pgcode", None) or "postgres_error"
        message = str(exc).splitlines()[0][:300]
    return {"status": status, "error_code": code,
            "error_message": message,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2)}


def revision_messages(base_context: str, state: PipelineState, *, is_refiner: bool = False) -> list[BaseMessage]:
    """Reconstruct multi-turn conversation history for SQL revision."""
    messages: list[BaseMessage] = [HumanMessage(content=base_context)]
    history = state.get("candidate_history") or []
    trace_by_idx = {
        entry["candidate_index"]: entry.get("result")
        for entry in (state.get("tool_trace") or [])
        if isinstance(entry, dict) and "candidate_index" in entry
    }
    last_idx = len(history) - 1
    for pos, item in enumerate(history):
        idx = item.get("candidate_index", pos)
        messages.append(AIMessage(content=str(item.get("sql") or "")))
        feedback = trace_by_idx[idx] if idx in trace_by_idx else (state.get("execution_feedback") if pos == last_idx else None)
        trigger = item.get("revision_trigger") or (state.get("revision_trigger") if pos == last_idx else None)
        messages.append(HumanMessage(content=format_feedback(feedback, trigger, is_refiner=is_refiner)))
    return messages


def is_duplicate_candidate(state: PipelineState, sql: str) -> bool:
    """Return True if normalized sql matches any previously attempted candidate."""
    candidate_norm = normalize_sql(sql)
    if not candidate_norm:
        return False
    return any(normalize_sql(item.get("sql")) == candidate_norm for item in (state.get("candidate_history") or []))


def execution_node(state: PipelineState) -> dict[str, Any]:
    """Invoke the execution tool and attach feedback to the current candidate."""
    sql = state["generated_sql"]
    try:
        result = execute_tool.invoke({"sql": sql, "db_id": state["db_id"]})
    except Exception as exc:
        result = {"status": "connection_error", "error_code": "backend_exception", "error_message": f"{type(exc).__name__}: {exc}"[:300]}
    status = result.get("status")
    preview_rows = result.get("preview_rows")
    is_all_null_row = (
        isinstance(preview_rows, list)
        and len(preview_rows) == 1
        and isinstance(preview_rows[0], dict)
        and bool(preview_rows[0])
        and all(value is None for value in preview_rows[0].values())
    )
    trigger = (
        "empty_result" if status == "success" and (preview_rows == [] or is_all_null_row)
        else status if status in {"sql_error", "timeout"}
        else None
    )
    history = [*state["candidate_history"]]
    history[-1] = {**history[-1], "execution_status": status, "error_code": result.get("error_code"), "revision_trigger": trigger}
    update = {"candidate_history": history, "execution_status": status,
              "execution_feedback": result, "revision_trigger": trigger,
              "final_sql": sql if status != "connection_error" else None,
              "tool_trace": [{"tool": "execute_tool", "candidate_index": state["candidate_count"] - 1,
                              "arguments": {"sql": sql}, "result": result,
                              "observed_at": datetime.now(timezone.utc).isoformat()}],
              "failure_detail": result.get("error_message") if status == "connection_error" else None}
    decision = route_execution({**state, **update})
    return {**update, "stop_reason": None if decision == "revise" else decision}


def route_execution(state: PipelineState) -> str:
    status = state["execution_status"]
    if status == "connection_error":
        return "database_unavailable"
    if status == "success" and state["revision_trigger"] is None:
        return "execution_passed"
    if state["revision_trigger"]:
        return "retry_limit" if state["retry_count"] >= MAX_REVISIONS else "revise"
    return "invalid_tool_result"


