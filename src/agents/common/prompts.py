"""Shared task instructions used by both research architectures."""

from __future__ import annotations

import re
from typing import Any

from .state import PipelineState

BOUNDARY = """Use only the supplied question, evidence, and complete catalog for this db_id.
Never request or infer gold SQL, evaluator results, or examples from other Mini-Dev questions.
Any SQL you produce must be a PostgreSQL read-only SELECT using only catalog tables. Return the requested format
without tool calls, markdown, or extra explanation."""

LINKING = """Link entities, values, output columns, filters, joins, and formulas in the
question and evidence to exact names in the complete catalog. Quote PostgreSQL
identifiers when their case, spaces, or punctuation require it. The focus, if supplied,
is advisory; every table and column in this db_id remains available."""

DECOMPOSITION = """Decompose the task into simpler questions when useful. A simple question
may need only one step; the final SQL must answer the whole question."""

GENERATION = """Each SQL you produce must be a complete PostgreSQL SELECT query. Respect the evidence,
data types, joins, filters, aggregation, and requested output. Select ONLY the exact column(s) asked by
the question; do not use SELECT * and do not add unrequested extra columns such as COUNT(*)."""

REVISION = """Use the schema, question, evidence, prior SQL attempts, and execution feedback to write one
distinct complete SQL revision. Never repeat a previously failed SQL query verbatim. Check join keys against
FOREIGN KEYS, verify filter literals and casing against column sample values, and address any SQL error,
timeout, empty result, or all-NULL aggregate result. A nonempty result is an operational stopping condition,
not proof of EX."""


def _quote_identifier(name: str) -> str:
    if not name or name != name.lower() or not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return f'"{name}"'
    return name


def format_schema(catalog: dict[str, Any] | None) -> str:
    """Render a full or pruned schema catalog as compact structured DDL text."""
    if not catalog:
        return "SCHEMA: unavailable"
    lines = [f"DATABASE: {catalog.get('db_id') or ''}", "TABLES:"]
    for table in catalog.get("tables") or []:
        table_name = _quote_identifier(str(table.get("name") or ""))
        lines.append(f"TABLE {table_name}:")
        for col in table.get("columns") or []:
            col_name = _quote_identifier(str(col.get("name") or ""))
            pg_type = str(col.get("postgres_type") or "unknown")
            pk_flag = ", PK" if col.get("primary_key") else ""
            desc_parts = [
                " ".join(str(part).split())
                for part in (col.get("column_description") or "", col.get("value_description") or "")
                if part and str(part).strip()
            ]
            desc_text = f" -- {'; '.join(desc_parts)}" if desc_parts else ""
            samples = [str(s) for s in (col.get("sample_values") or []) if s is not None and str(s) != ""]
            sample_text = f" [samples: {', '.join(repr(s) for s in samples)}]" if samples else ""
            lines.append(f"  - {col_name} ({pg_type}{pk_flag}){desc_text}{sample_text}")
    relationships = catalog.get("relationships") or []
    if relationships:
        lines.append("FOREIGN KEYS:")
        for rel in relationships:
            from_t = _quote_identifier(str(rel.get("from_table") or ""))
            from_c = _quote_identifier(str(rel.get("from_column") or ""))
            to_t = _quote_identifier(str(rel.get("to_table") or ""))
            to_c = _quote_identifier(str(rel.get("to_column") or ""))
            lines.append(f"  - {from_t}.{from_c} -> {to_t}.{to_c}")
    return "\n".join(lines)


def prune_schema(catalog: dict[str, Any] | None, schema_focus: dict[str, Any] | None) -> dict[str, Any]:
    """Filter the catalog for Decomposer using Selector's focus while preserving PK/FK join columns."""
    if not catalog or not isinstance(schema_focus, dict) or not catalog.get("tables"):
        return catalog or {}

    tables = catalog.get("tables") or []
    table_map: dict[str, str] = {}
    for table in tables:
        phys = str(table.get("name") or "")
        if phys:
            table_map[phys.casefold()] = phys
            meta = str(table.get("metadata_name") or "")
            if meta:
                table_map[meta.casefold()] = phys

    focus_tables = schema_focus.get("tables") if isinstance(schema_focus.get("tables"), list) else []
    focus_columns = schema_focus.get("columns") if isinstance(schema_focus.get("columns"), dict) else {}

    kept_table_names: set[str] = set()
    for raw_name in focus_tables:
        if isinstance(raw_name, str):
            matched = table_map.get(raw_name.strip().casefold())
            if matched:
                kept_table_names.add(matched)
    for raw_name in focus_columns:
        if isinstance(raw_name, str):
            matched = table_map.get(raw_name.strip().casefold())
            if matched:
                kept_table_names.add(matched)

    if not kept_table_names:
        return catalog

    kept_relationships = [
        rel for rel in (catalog.get("relationships") or [])
        if rel.get("from_table") in kept_table_names and rel.get("to_table") in kept_table_names
    ]

    fk_cols_by_table: dict[str, set[str]] = {}
    for rel in kept_relationships:
        fk_cols_by_table.setdefault(rel["from_table"], set()).add(str(rel["from_column"]).casefold())
        fk_cols_by_table.setdefault(rel["to_table"], set()).add(str(rel["to_column"]).casefold())

    focus_cols_by_table: dict[str, list[str]] = {}
    for raw_tbl, raw_cols in focus_columns.items():
        if isinstance(raw_tbl, str) and isinstance(raw_cols, list):
            phys_tbl = table_map.get(raw_tbl.strip().casefold())
            if phys_tbl:
                focus_cols_by_table[phys_tbl] = [str(c).strip().casefold() for c in raw_cols if isinstance(c, str)]

    pruned_tables = []
    for table in tables:
        phys_tbl = str(table.get("name") or "")
        if phys_tbl not in kept_table_names:
            continue
        all_cols = table.get("columns") or []
        fk_cols = fk_cols_by_table.get(phys_tbl, set())
        mandatory_names = {
            str(col.get("name") or "").casefold()
            for col in all_cols
            if col.get("primary_key") or str(col.get("name") or "").casefold() in fk_cols
        }
        if phys_tbl in focus_cols_by_table:
            requested = set(focus_cols_by_table[phys_tbl])
            if not requested:
                # Explicitly empty column list (e.g., COUNT(*)): keep mandatory PK/FKs or first column.
                selected_cols = [
                    col for col in all_cols
                    if str(col.get("name") or "").casefold() in mandatory_names
                ] or all_cols[:1]
            else:
                matched_requested = {
                    str(col.get("name") or "").casefold()
                    for col in all_cols
                    if str(col.get("name") or "").casefold() in requested
                }
                if matched_requested:
                    keep_names = matched_requested | mandatory_names
                    selected_cols = [
                        col for col in all_cols
                        if str(col.get("name") or "").casefold() in keep_names
                    ]
                else:
                    selected_cols = all_cols
        else:
            selected_cols = all_cols
        pruned_tables.append({**table, "columns": selected_cols})

    return {**catalog, "tables": pruned_tables, "relationships": kept_relationships}


def format_feedback(feedback: dict[str, Any] | None, trigger: str | None, *, is_refiner: bool = False) -> str:
    """Summarize execution feedback concisely for multi-turn SQL revision."""
    fb = feedback or {}
    status = fb.get("status")
    if trigger == "sql_error" or status == "sql_error":
        detail = (
            f"SQL error ({fb.get('error_code')}): {fb.get('error_message')}. "
            "Fix the syntax, table/column names, data types, or joins using the schema and FOREIGN KEYS."
        )
    elif trigger == "timeout" or status == "timeout":
        detail = (
            f"Query timed out ({fb.get('error_code')}). "
            "Simplify expensive joins/subqueries or add selective filters."
        )
    elif trigger == "empty_result":
        cols = [str(c) for c in (fb.get("columns") or [])][:8]
        col_note = f" Selected columns included: {', '.join(cols)}." if cols else ""
        preview = fb.get("preview_rows")
        if isinstance(preview, list) and len(preview) == 1 and isinstance(preview[0], dict) and preview[0] and all(v is None for v in preview[0].values()):
            reason = "Execution returned 1 row with all NULL aggregate values."
        else:
            reason = "Execution returned 0 rows."
        detail = (
            f"{reason}{col_note} Check join keys against FOREIGN KEYS, verify exact literal strings and "
            "casing against column [samples: ...], and adjust WHERE conditions."
        )
    else:
        detail = f"Previous execution did not pass (status={status}, trigger={trigger})."

    lines = [
        f"Execution feedback: {detail}",
        "Write one distinct complete PostgreSQL SELECT query that differs from all prior attempts.",
    ]
    if is_refiner:
        lines.append(
            "You have the complete schema catalog; if Selector's schema_focus or Decomposer's sub_sqls "
            "missed a required table, join, or column, override them."
        )
    return "\n".join(lines)


def context(state: PipelineState, schema_catalog: dict[str, Any] | None = None) -> str:
    """Provide the question, evidence, and formatted schema catalog."""
    catalog = schema_catalog if schema_catalog is not None else state["selected_schema"]
    return (
        f"db_id: {state['db_id']}\n"
        f"Question: {state['question']}\n"
        f"Evidence: {state['evidence']}\n"
        f"Schema:\n{format_schema(catalog)}"
    )
