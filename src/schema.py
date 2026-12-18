"""Build and cache one complete PostgreSQL catalog per Mini-Dev db_id."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg2
from psycopg2 import sql as pg_sql
from psycopg2.extensions import connection as PostgreSQLConnection

from config import DATA_ROOT, SCHEMA_CACHE_ROOT, SCHEMA_METADATA_PATH
from database import read_only_connection, set_statement_timeout


def _metadata() -> dict[str, dict[str, Any]]:
    groups = json.loads(SCHEMA_METADATA_PATH.read_text(encoding="utf-8"))
    return {group["db_id"]: group for group in groups}


def _descriptions(db_id: str, table_name: str) -> dict[str, dict[str, str]]:
    path = DATA_ROOT / "dev_databases" / db_id / "database_description" / f"{table_name}.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="", errors="replace") as handle:
        return {row["original_column_name"].casefold(): row for row in csv.DictReader(handle)
                if row.get("original_column_name")}


def _format_sample(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        text = value.isoformat()
    elif isinstance(value, Decimal):
        text = str(value)
    else:
        text = " ".join(str(value).split())
    return text if len(text) <= 40 else text[:37] + "..."


def _sample_values(connection: Any, table_name: str, column_name: str, data_type: str, limit: int = 3) -> list[str]:
    if "bytea" in data_type.lower():
        return []
    is_pg = isinstance(connection, PostgreSQLConnection)
    query = pg_sql.SQL(
        "SELECT DISTINCT {col} FROM ("
        "SELECT {col} FROM public.{tbl} WHERE {col} IS NOT NULL LIMIT 1000"
        ") AS sample_rows LIMIT %s"
    ).format(col=pg_sql.Identifier(column_name), tbl=pg_sql.Identifier(table_name))
    try:
        with connection.cursor() as cursor:
            if is_pg:
                cursor.execute("SAVEPOINT sample_col")
            try:
                cursor.execute(query, (limit,))
                rows = cursor.fetchall()
            except Exception:
                if is_pg:
                    cursor.execute("ROLLBACK TO SAVEPOINT sample_col")
                return []
            if is_pg:
                cursor.execute("RELEASE SAVEPOINT sample_col")
    except Exception:
        return []
    seen: list[str] = []
    for row in rows:
        if not row or len(row) != 1 or row[0] is None:
            continue
        formatted = _format_sample(row[0])
        if formatted and formatted not in seen:
            seen.append(formatted)
        if len(seen) >= limit:
            break
    return seen


def search_schema(db_id: str) -> dict[str, Any]:
    """Build a full catalog from metadata, descriptions, and PostgreSQL types."""
    group = _metadata()[db_id]
    names = group["table_names_original"]
    keys = {index for entry in group["primary_keys"]
            for index in (entry if isinstance(entry, list) else [entry])}
    columns: dict[str, list[dict[str, Any]]] = defaultdict(list)
    references = {}
    for index, (table_index, column_name) in enumerate(group["column_names_original"]):
        if table_index < 0:
            continue
        table_name = names[table_index]
        references[index] = (table_name.casefold(), column_name.casefold())
        columns[table_name].append({"name": column_name.casefold(), "primary_key": index in keys})
    with read_only_connection() as connection:
        if isinstance(connection, PostgreSQLConnection):
            set_statement_timeout(connection, 10_000)
        with connection.cursor() as cursor:
            cursor.execute("""SELECT table_name, column_name, data_type FROM information_schema.columns
                              WHERE table_schema = 'public' AND table_name = ANY(%s)""",
                           ([name.casefold() for name in names],))
            types = {(table.casefold(), column.casefold()): (table, column, data_type)
                     for table, column, data_type in cursor.fetchall()}
        relationships = [
            {"from_table": types[references[source]][0], "from_column": types[references[source]][1],
             "to_table": types[references[target]][0], "to_column": types[references[target]][1],
             "source": "bird_metadata"}
            for source, target in group["foreign_keys"]
        ]
        tables = []
        for table_name in names:
            physical_name = table_name.casefold()
            details = _descriptions(db_id, table_name)
            visible_columns = []
            for column in columns[table_name]:
                name = column["name"]
                description = details.get(name, {})
                physical_table, physical_column, data_type = types[(physical_name, name)]
                sample_values = _sample_values(connection, physical_table, physical_column, data_type)
                visible_columns.append({
                    **column,
                    "name": physical_column,
                    "postgres_type": data_type,
                    "column_description": description.get("column_description") or "",
                    "value_description": description.get("value_description") or "",
                    "sample_values": sample_values,
                })
            tables.append({"name": physical_table, "metadata_name": table_name,
                           "columns": visible_columns})
    return {"status": "success", "db_id": db_id, "tables": tables,
            "relationships": relationships}


def prepare_schema_cache() -> int:
    SCHEMA_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    for db_id in _metadata():
        path = SCHEMA_CACHE_ROOT / f"{db_id}.json"
        path.write_text(json.dumps(search_schema(db_id), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return len(_metadata())


def read_cached_schema(db_id: str) -> dict[str, Any]:
    path = SCHEMA_CACHE_ROOT / f"{db_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
