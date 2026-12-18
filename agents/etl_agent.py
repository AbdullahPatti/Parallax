"""ReAct agent for ETL: it reasons, calls a tool, reads the result, and repeats until the job is done."""
import csv
import os
import sys
from contextlib import closing
from itertools import islice

import psycopg2
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware, ModelCallLimitMiddleware, ModelFallbackMiddleware, wrap_model_call,
)
from langchain.tools import tool
from psycopg2 import sql

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.sql_analyst import is_safe_query
from utils.database import connect, get_schema
from utils.feed_db import CSV_DIR, add_keys, load_csv
from utils.llm_pick import high_fallback, is_down, llm_pick


def csv_path(name: str):
    """Resolve a CSV by name, only inside data/: the name comes from the LLM, so never trust it as a path."""
    files = {p.stem.lower(): p for p in CSV_DIR.glob("*.csv")}
    path = files.get(name.lower().removesuffix(".csv"))
    if not path:
        raise ValueError(f"No such CSV. Available: {', '.join(sorted(files)) or 'none'}")
    return path


@tool
def list_csv_files() -> str:
    """List the CSV files in data/ that can be loaded, with their columns."""
    lines = []
    for path in sorted(CSV_DIR.glob("*.csv")):
        with open(path, encoding="utf-8-sig", newline="") as f:
            lines.append(f"{path.stem}: {', '.join(next(csv.reader(f), []))}")
    return "\n".join(lines) or "data/ has no CSV files."


@tool
def preview_csv(name: str, rows: int = 5) -> str:
    """Show the header and the first rows of one CSV file, to check its data before loading it."""
    with open(csv_path(name), encoding="utf-8-sig", newline="") as f:
        return "\n".join(" | ".join(r) for r in islice(csv.reader(f), min(rows, 20) + 1))


@tool
def describe_database() -> str:
    """Show the tables and views in Postgres: their columns, types, keys and category values."""
    try:
        return get_schema()
    except RuntimeError as e:
        return str(e)


@tool
def load_csv_files(names: list[str]) -> str:
    """Load CSV files into Postgres, one table each, with inferred column types, then add primary and foreign keys.
    Files whose table already exists are skipped."""
    paths = [csv_path(n) for n in names]
    report = []
    # one transaction, as in feed_db: a bad file leaves the database untouched
    with closing(connect()) as conn, conn, conn.cursor() as cur:
        for path in paths:
            report.append(f"{path.name}: {load_csv(cur, path)}")
        add_keys(cur, [p.stem.lower() for p in CSV_DIR.glob("*.csv")])
    return "\n".join(report)


@tool
def create_view(name: str, select_query: str) -> str:
    """Transform step: save a SELECT query as a Postgres view (e.g. a cleaned or joined table).
    The SQL analyst can then query it like a table. An existing view with this name is replaced."""
    if not is_safe_query(select_query):
        return "Rejected: the query must be a single read-only SELECT."
    try:
        with closing(connect()) as conn, conn, conn.cursor() as cur:
            cur.execute("SET statement_timeout = '15s'")
            cur.execute(sql.SQL("CREATE OR REPLACE VIEW {} AS ").format(sql.Identifier(name)) + sql.SQL(select_query))
    except psycopg2.Error as e:
        return f"Failed: {e}"
    return f"View {name} created."


@tool
def drop_table(name: str) -> str:
    """Drop a table or view, e.g. to reload its CSV. A person must approve every drop before it runs."""
    try:
        with closing(connect()) as conn, conn, conn.cursor() as cur:
            cur.execute(
                "SELECT table_type FROM information_schema.tables WHERE table_schema = 'public' AND table_name = %s",
                (name,),
            )
            row = cur.fetchone()
            if not row:
                return f"No table or view named {name}."
            kind = sql.SQL("VIEW" if row[0] == "VIEW" else "TABLE")
            # no CASCADE: dropping users must not silently take rides' foreign key with it
            cur.execute(sql.SQL("DROP {} {}").format(kind, sql.Identifier("public", name)))
    except psycopg2.Error as e:
        return f"Failed: {e}"
    return f"Dropped {name}."


@wrap_model_call
def skip_down_model(request, handler):
    """Circuit breaker for the agent: while gemini-3.5-flash is marked down, go straight to the fallback."""
    return handler(request.override(model=high_fallback()) if is_down("gemini-3.5-flash") else request)


etl_agent = create_agent(
    llm_pick("high", fallback=False),
    tools=[list_csv_files, preview_csv, describe_database, load_csv_files, create_view, drop_table],
    system_prompt=(
        "You are a data engineer for a PostgreSQL database. You extract data from CSV files in data/, "
        "load it into tables, and transform it with views. Look before you act: list or preview files and "
        "describe the database first. To reload a table, drop it with drop_table, then load its CSV. "
        "When a drop is needed, call drop_table directly: the system pauses and asks the person to approve it, "
        "so never ask for approval in text. If the drop is rejected, stop and say so. You cannot answer questions "
        "about the data itself; another agent does that. Finish with a short summary of what you did."
    ),
    middleware=[
        skip_down_model,
        ModelFallbackMiddleware(high_fallback()),  # same idea as llm_pick("high"), but for an agent
        ModelCallLimitMiddleware(run_limit=12),  # a ReAct loop can spin; cap it
        # human in the loop: pause before drop_table; needs a checkpointer (the router's, when run from there)
        HumanInTheLoopMiddleware(interrupt_on={"drop_table": {"allowed_decisions": ["approve", "reject"]}}),
    ],
)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # Windows consoles can't print every character an LLM returns
    assert csv_path("rides.csv") == csv_path("RIDES")
    try:
        csv_path("../.env")
        raise AssertionError("path escape not blocked")
    except ValueError:
        pass

    request = " ".join(sys.argv[1:]) or "Which CSV files are there, and which are already loaded?"
    result = etl_agent.invoke({"messages": [("user", request)]})
    print(result["messages"][-1].text)
