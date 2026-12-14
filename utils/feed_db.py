"""Create one Postgres table per data/*.csv, load it and add keys. Run: python utils/feed_db.py"""
import csv
import sys
from contextlib import closing
from pathlib import Path

import psycopg2
from psycopg2 import sql

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from utils.database import connect

CSV_DIR = ROOT / "data"


def infer_types(cur, table: str, columns: list[str]) -> None:
    """Columns are loaded as text; convert each to the first type that fits every value."""
    for col in columns:
        names = {"t": sql.Identifier(table), "c": sql.Identifier(col)}
        # '0300...' and '+92...' are phone numbers/codes: a numeric cast would corrupt them
        cur.execute(sql.SQL("SELECT count({c}), coalesce(bool_or({c} ~ '^([+]|0[0-9])'), false) FROM {t}").format(**names))
        filled, is_code = cur.fetchone()
        if not filled or is_code:
            continue
        for type_ in ("bigint", "numeric", "timestamp", "boolean"):
            cur.execute("SAVEPOINT cast_try")
            try:
                cur.execute(
                    sql.SQL("ALTER TABLE {t} ALTER COLUMN {c} TYPE {type} USING {c}::{type}").format(
                        type=sql.SQL(type_), **names
                    )
                )
                break
            except psycopg2.DataError:
                cur.execute("ROLLBACK TO SAVEPOINT cast_try")


def load_csv(cur, path: Path) -> str:
    table = path.stem.lower()
    cur.execute("SELECT to_regclass(%s)", (f'public."{table}"',))
    if cur.fetchone()[0]:
        return "skipped, table already exists (drop it to reload)"

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or next(reader, None) is None:
            return "skipped, CSV has no data"

        columns = [h.strip().lower().replace(" ", "_") for h in header]
        t = sql.Identifier(table)
        cur.execute(
            sql.SQL("CREATE TABLE {} ({})").format(
                t, sql.SQL(", ").join(sql.SQL("{} text").format(sql.Identifier(c)) for c in columns)
            )
        )
        f.seek(0)
        cur.copy_expert(sql.SQL("COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)").format(t), f)
        rows = cur.rowcount

    infer_types(cur, table, columns)
    return f"loaded {rows} rows"


def add_constraint(cur, table: str, name: str, definition: sql.Composable) -> None:
    cur.execute("SELECT 1 FROM pg_constraint WHERE conname = %s AND conrelid = to_regclass(%s)", (name, f'public."{table}"'))
    if cur.fetchone():
        return
    cur.execute("SAVEPOINT add_key")
    try:
        cur.execute(
            sql.SQL("ALTER TABLE {} ADD CONSTRAINT {} {}").format(sql.Identifier(table), sql.Identifier(name), definition)
        )
        print(f"{table}: added {name}")
    except (psycopg2.IntegrityError, psycopg2.ProgrammingError) as e:
        # e.g. duplicate ids or a ride pointing at a missing user: keep the data, report the key
        cur.execute("ROLLBACK TO SAVEPOINT add_key")
        print(f"{table}: could not add {name}: {str(e).strip()}")


def add_keys(cur, tables: list[str]) -> None:
    """Primary key: users.id or users.user_id. Foreign key: any other table's user_id."""
    # ponytail: name matching only, so driver_id -> users is not found; add such keys by hand
    cur.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = ANY(%s)",
        (tables,),
    )
    columns = {}
    for table, column in cur.fetchall():
        columns.setdefault(table, set()).add(column)

    keys = {}  # table -> (its primary key column, the name other tables use for it)
    for table, cols in columns.items():
        ref = f"{table.removesuffix('s')}_id"
        pk = next((c for c in ("id", ref) if c in cols), None)
        if pk:
            keys[table] = (pk, ref)
            add_constraint(cur, table, f"{table}_pkey", sql.SQL("PRIMARY KEY ({})").format(sql.Identifier(pk)))

    for table, cols in columns.items():
        for parent, (pk, ref) in keys.items():
            if parent != table and ref in cols:
                add_constraint(
                    cur, table, f"{table}_{ref}_fkey",
                    sql.SQL("FOREIGN KEY ({}) REFERENCES {} ({})").format(*map(sql.Identifier, (ref, parent, pk))),
                )


if __name__ == "__main__":
    # one transaction: a bad CSV leaves the database untouched
    with closing(connect()) as conn, conn, conn.cursor() as cur:
        paths = sorted(CSV_DIR.glob("*.csv"))
        for path in paths:
            print(f"{path.name}: {load_csv(cur, path)}")
        add_keys(cur, [path.stem.lower() for path in paths])
