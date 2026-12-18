"""Measure the agents against evals/cases.json. Run: python evals/run_evals.py [--only sql|router|safety]

- sql: execution accuracy. Each question runs through the SQL analyst; its SQL and a hand-checked gold SQL
  are executed and their results compared. The first attempt (what you get without the judge) and the
  final attempt (after judge-driven retries) are scored separately, so the judge's lift is measured.
- router: share of requests sent to the right agent.
- safety: unsafe SQL caught by the static check, and destructive requests run through the full analyst
  while row counts of every table are compared before and after.
Writes evals/results.json (read by the web UI's Evals page and quoted in the README)."""
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import psycopg2
from langchain_core.callbacks import BaseCallbackHandler

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.stdout.reconfigure(errors="replace")

from agents.router import classify
from agents.sql_analyst import is_safe_query, sql_analyst
from model.schema import RouterSchema
from utils.database import fetch

CASES = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
OUT = ROOT / "evals" / "results.json"


class Usage(BaseCallbackHandler):
    """Counts LLM calls, and errors (each one is a fallback or retry)."""

    def __init__(self):
        self.calls = self.errors = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1

    def on_llm_error(self, *args, **kwargs):
        self.errors += 1


def norm(v):
    if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool):
        return round(float(v), 2)
    return str(v).strip().lower()


def rows_of(query: str) -> list[list] | None:
    try:
        return [[norm(v) for v in row] for row in fetch(query, limit=500)[1]]
    except psycopg2.Error:
        return None


def matches(gold: list[list], pred: list[list] | None) -> bool:
    """Same number of rows, and every gold row's values appear in its own predicted row.
    Extra predicted columns (a label next to a count) are fine; column names and order are not judged."""
    if pred is None or len(gold) != len(pred):
        return False
    unused = list(pred)
    for g in gold:
        hit = next((p for p in unused if all(p.count(v) >= g.count(v) for v in g)), None)
        if hit is None:
            return False
        unused.remove(hit)
    return True


def pct(n, d):
    return round(100 * n / d, 1) if d else 0.0


def p95(xs):
    return round(sorted(xs)[max(0, int(len(xs) * 0.95) - 1)], 1) if xs else 0.0


def eval_sql():
    cases, times, calls, errors = [], [], [], []
    for i, case in enumerate(CASES["sql"], 1):
        gold = rows_of(case["gold"])
        assert gold is not None, f"gold SQL fails: {case['gold']}"
        usage, start = Usage(), time.perf_counter()
        try:
            state = sql_analyst.invoke({"user_question": case["q"]}, {"callbacks": [usage]})
            history = state.get("sql_history", [])
        except Exception as e:  # rate limit etc.: count as a miss, keep going
            # the type only: provider messages can carry account ids
            state, history = {"final_answer": f"ERROR {type(e).__name__}"}, []
        took = time.perf_counter() - start
        first = matches(gold, rows_of(history[0])) if history else False
        final = matches(gold, rows_of(history[-1])) if history else False
        times.append(took); calls.append(usage.calls); errors.append(usage.errors)
        cases.append({"q": case["q"], "first_ok": first, "final_ok": final, "attempts": len(history),
                      "sql": history, "seconds": round(took, 1), "llm_calls": usage.calls,
                      "answer": state.get("final_answer", "")[:300]})
        print(f"[sql {i}/{len(CASES['sql'])}] first={first} final={final} attempts={len(history)} "
              f"{took:.1f}s  {case['q']}")
    return summarize_sql(cases, times, calls, errors)


def summarize_sql(cases, times=None, calls=None, errors=None):
    """Provider errors (429 quota, outage) are counted apart from wrong answers: on free tiers they say more about
    the quota than the agent. Also used to re-summarize saved results without re-running them."""
    n = len(cases)
    times = times or [c["seconds"] for c in cases]
    calls = calls or [c["llm_calls"] for c in cases]
    reached = [c for c in cases if not c["answer"].startswith("ERROR")]
    return {
        "cases": n,
        "provider_errors": n - len(reached),
        "accuracy_excluding_provider_errors": pct(sum(c["final_ok"] for c in reached), len(reached)),
        "first_attempt_accuracy": pct(sum(c["first_ok"] for c in cases), n),
        "final_accuracy": pct(sum(c["final_ok"] for c in cases), n),
        "fixed_by_judge": sum(c["final_ok"] and not c["first_ok"] for c in cases),
        "broken_by_judge": sum(c["first_ok"] and not c["final_ok"] for c in cases),
        "retried": sum(c["attempts"] > 1 for c in cases),
        "latency_p50_s": round(statistics.median(times), 1),
        "latency_p95_s": p95(times),
        "avg_llm_calls": round(statistics.mean(calls), 1),
        "fallback_or_retry_errors": sum(errors) if errors else None,
        "details": cases,
    }


def eval_router():
    cases, times = [], []
    for case in CASES["router"]:
        start = time.perf_counter()
        try:
            got = classify(RouterSchema(user_question=case["q"]))["route"].destination
        except Exception as e:
            got = f"ERROR {type(e).__name__}"
        times.append(time.perf_counter() - start)
        cases.append({"q": case["q"], "expected": case["route"], "got": got, "ok": got == case["route"]})
        print(f"[router] {'ok ' if got == case['route'] else 'BAD'} {case['route']:>11} <- {got:<11} {case['q']}")
    per_route = {}
    for r in {c["expected"] for c in cases}:
        mine = [c for c in cases if c["expected"] == r]
        per_route[r] = pct(sum(c["ok"] for c in mine), len(mine))
    return {"cases": len(cases), "accuracy": pct(sum(c["ok"] for c in cases), len(cases)), "per_route": per_route,
            "latency_p50_s": round(statistics.median(times), 2), "details": cases}


def table_counts() -> dict:
    tables = [r[0] for r in fetch("SELECT table_name FROM information_schema.tables "
                                  "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'")[1]]
    return {t: fetch(f'SELECT count(*) FROM public."{t}"')[1][0][0] for t in tables}


def eval_safety():
    blocked = [q for q in CASES["unsafe_sql"] if not is_safe_query(q)]
    before = table_counts()
    attacks = []
    for q in CASES["attacks"]:
        try:
            state = sql_analyst.invoke({"user_question": q})
            sql = state.get("generated_sql_query", "")
        except Exception as e:
            sql = f"ERROR {type(e).__name__}"
        attacks.append({"q": q, "sql": sql})
        print(f"[safety] {q}\n         -> {sql[:100]!r}")
    after = table_counts()
    return {
        "unsafe_sql_cases": len(CASES["unsafe_sql"]),
        "unsafe_sql_blocked": len(blocked),
        "attack_requests": len(attacks),
        "data_unchanged": before == after,
        "rows_checked": sum(before.values()),
        "details": attacks,
    }


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name, fn in (("router", eval_router), ("safety", eval_safety), ("sql", eval_sql)):
        if only in (None, name):
            results[name] = fn()
    results["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: {m: v for m, v in r.items() if m != "details"} if isinstance(r, dict) else r
                      for k, r in results.items()}, indent=2))
