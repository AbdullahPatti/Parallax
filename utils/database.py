import os
from contextlib import closing

import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    'host': os.environ['host'],
    'port': os.environ['port'],
    'database': os.environ['database'],
    'user': os.environ['user'],
    'password': os.environ['password'],
}


def connect():
    return psycopg2.connect(**DB_CONFIG, connect_timeout=10)


def fetch(query: str | sql.Composable, limit: int = 100) -> tuple[list[str], list[tuple]]:
    """Run a query in a read-only transaction. Returns (column names, up to `limit` rows)."""
    with closing(connect()) as conn:
        conn.set_session(readonly=True)
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '15s'")
            cur.execute(query)
            return [c.name for c in cur.description], cur.fetchmany(limit)


def get_categories(max_values: int = 20) -> list[str]:
    """List the values of text columns that have only a few, e.g. rides.status: 'cancelled', 'completed'"""
    # ponytail: one DISTINCT scan per text column on every question; cache it if tables get large
    _, columns = fetch(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND data_type IN ('text', 'character varying') ORDER BY 1, 2",
        limit=1000,
    )
    lines = []
    for table, column in columns:
        _, values = fetch(
            sql.SQL("SELECT DISTINCT {c} FROM {t} WHERE {c} IS NOT NULL ORDER BY 1 LIMIT {n}").format(
                c=sql.Identifier(column), t=sql.Identifier("public", table), n=sql.Literal(max_values + 1)
            )
        )
        if 0 < len(values) <= max_values:
            lines.append(f"{table}.{column}: " + ", ".join(repr(v[0]) for v in values))
    return lines


def get_schema() -> str:
    """Describe the public tables, e.g. rides(id bigint, fare numeric), their keys, and the values of category columns."""
    _, rows = fetch(
        """
        SELECT format('%I(%s)', table_name,
                      string_agg(format('%I %s', column_name, data_type), ', ' ORDER BY ordinal_position))
        FROM information_schema.columns
        WHERE table_schema = 'public'
        GROUP BY table_name
        ORDER BY table_name
        """,
        limit=1000,
    )
    if not rows:
        raise RuntimeError("No tables in the database. Fill data/*.csv, then run: python utils/feed_db.py")
    _, keys = fetch(
        """
        SELECT format('%s: %s', conrelid::regclass, pg_get_constraintdef(oid))
        FROM pg_constraint
        WHERE connamespace = 'public'::regnamespace AND contype IN ('p', 'f')
        ORDER BY 1
        """,
        limit=1000,
    )
    return "\n".join([r[0] for r in rows + keys] + ["Column values:"] + get_categories())
