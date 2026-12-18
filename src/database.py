"""PostgreSQL connection lifecycle for read-only experimental queries."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg2
from psycopg2.extensions import connection as PostgreSQLConnection

from config import DB_CONNECT_TIMEOUT_SECONDS, required_env


@contextmanager
def read_only_connection() -> Iterator[PostgreSQLConnection]:
    """Open a read-only transaction and close its connection in all cases."""
    connection = psycopg2.connect(
        required_env("BIRD_DATABASE_URL"),
        connect_timeout=DB_CONNECT_TIMEOUT_SECONDS,
    )
    try:
        connection.set_session(readonly=True, autocommit=False)
        with connection:
            yield connection
    finally:
        connection.close()


def set_statement_timeout(connection: PostgreSQLConnection, milliseconds: int) -> None:
    """Apply a transaction-local PostgreSQL timeout to subsequent statements."""
    with connection.cursor() as cursor:
        cursor.execute("SELECT set_config('statement_timeout', %s, true)", (str(milliseconds),))
