"""Shared parsing and token metadata for both agent architectures."""

from __future__ import annotations

import json
import re
from typing import Any


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def normalize_sql(sql: str | None) -> str:
    """Normalize whitespace and trailing semicolons for duplicate-revision comparison."""
    return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).strip()


def raw_preview(content: Any, limit: int = 400) -> str:
    """Build a compact single-line snippet of raw model output for error logs."""
    return " ".join(content_text(content).split())[:limit]


def _strip_sql_fence(text: str) -> str:
    text = text.strip()
    fenced = re.fullmatch(
        r"```(?:sql|postgresql|postgres)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        return fenced.group(1).strip()
    block = re.search(
        r"```(?:sql|postgresql|postgres)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if block:
        return block.group(1).strip()
    return text


def sql_text(response: Any) -> str:
    """Extract the model's SQL text, stripping an optional Markdown SQL fence."""
    return _strip_sql_fence(content_text(response.content))


def parse_json_objects(content: Any) -> list[dict[str, Any]]:
    """Extract one or more JSON objects sequentially while tolerating prose and raw newlines."""
    text = content_text(content).strip()
    decoder = json.JSONDecoder(strict=False)
    objects: list[dict[str, Any]] = []
    pos = 0
    while pos < len(text):
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            value, end_pos = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        pos = max(end_pos, start + 1)
    if not objects:
        raise ValueError("Response must contain a valid JSON object")
    return objects


def parse_json_object(content: Any) -> dict[str, Any]:
    objects = parse_json_objects(content)
    for obj in objects:
        if "schema_focus" in obj:
            return obj
    return objects[0]


def parse_schema_focus(content: Any) -> tuple[dict[str, Any], str]:
    """Extract the Selector's JSON fields for the next agent."""
    value = parse_json_object(content)
    return value["schema_focus"], value["schema_rationale"]


def parse_decomposition(content: Any) -> tuple[list[str], list[str], str]:
    """Read aligned sub-question/sub-SQL lists and final_sql from one or more JSON objects."""
    objects = parse_json_objects(content)
    if len(objects) == 1:
        value = objects[0]
        questions = value["sub_questions"]
        sqls = value["sub_sqls"]
        if not isinstance(questions, list) or not isinstance(sqls, list):
            raise ValueError("sub_questions and sub_sqls must be lists")
        if not 1 <= len(questions) <= 5 or len(questions) != len(sqls):
            raise ValueError("sub_questions and sub_sqls must have 1-5 aligned entries")
        if any(not isinstance(item, str) or not item.strip() for item in questions + sqls):
            raise ValueError("sub_questions and sub_sqls must contain nonempty strings")
        cleaned_questions = [item.strip() for item in questions]
        cleaned_sqls = [_strip_sql_fence(item) for item in sqls]
        if "final_sql" in value:
            raw_final = value["final_sql"]
            if not isinstance(raw_final, str) or not raw_final.strip():
                raise ValueError("final_sql must be a nonempty string")
            final_sql = _strip_sql_fence(raw_final)
        else:
            final_sql = cleaned_sqls[-1]
        return cleaned_questions, cleaned_sqls, final_sql

    merged_questions: list[str] = []
    merged_sqls: list[str] = []
    explicit_finals: list[str] = []
    for obj in objects:
        q_val = obj.get("sub_questions")
        s_val = obj.get("sub_sqls")
        if (
            isinstance(q_val, list) and isinstance(s_val, list)
            and q_val and len(q_val) == len(s_val)
            and all(isinstance(item, str) and item.strip() for item in q_val + s_val)
        ):
            merged_questions.extend(item.strip() for item in q_val)
            merged_sqls.extend(_strip_sql_fence(item) for item in s_val)
        raw_final = obj.get("final_sql")
        if isinstance(raw_final, str) and raw_final.strip():
            explicit_finals.append(_strip_sql_fence(raw_final))

    if not merged_questions:
        raise ValueError("sub_questions and sub_sqls must contain at least 1 aligned entry")
    if len(merged_questions) > 5:
        merged_questions = merged_questions[-5:]
        merged_sqls = merged_sqls[-5:]
    final_sql = explicit_finals[-1] if explicit_finals else merged_sqls[-1]
    return merged_questions, merged_sqls, final_sql


def usage(response: Any, phase: str, duration_ms: float, started_at: str, finished_at: str) -> dict[str, Any]:
    metadata = response.usage_metadata or {}
    fallback = response.response_metadata.get("token_usage") or {}
    output_details = metadata.get("output_token_details") or {}
    fallback_details = fallback.get("completion_tokens_details") or {}
    response_metadata = response.response_metadata
    return {
        "phase": phase,
        "model": response_metadata.get("model_name") or response_metadata.get("model"),
        "provider": response_metadata.get("provider") or response_metadata.get("model_provider"),
        "input_tokens": metadata.get("input_tokens", fallback.get("prompt_tokens")),
        "output_tokens": metadata.get("output_tokens", fallback.get("completion_tokens")),
        "total_tokens": metadata.get("total_tokens", fallback.get("total_tokens")),
        "reasoning_tokens": output_details.get("reasoning", fallback_details.get("reasoning_tokens")),
        "duration_ms": round(duration_ms, 2),
        "started_at": started_at,
        "finished_at": finished_at,
    }
