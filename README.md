# Parallax

**Agentic analytics over PostgreSQL.** Ask a question in plain English and a router hands it to the right agent:
an **SQL analyst** that writes, safety-checks, runs and *judges* its own SQL, or an **ETL agent** (a ReAct loop with
tools) that loads CSVs, builds views and asks a human before it deletes anything. Every step streams live to a
React UI, where you can open any step and see its model, prompt output, SQL, result rows and timing.

![Parallax: a question flowing through the SQL analyst pipeline, with the Write SQL step opened](docs/chat-pipeline.jpg)

Built with **LangGraph, LangChain, Pydantic, PostgreSQL, FastAPI and React**. It covers ReAct agents, a router architecture,
LLM as a judge, human in the loop, context engineering, tiered models with fallbacks, persistent memory and an
evaluation harness.

---

## Results

Measured by [`evals/run_evals.py`](evals/run_evals.py) on the hand-checked cases in
[`evals/cases.json`](evals/cases.json) (see [Evaluation](#evaluation) for the method). Written as
*accomplished X, as measured by Y, by doing Z*:

- **Accomplished 94.1% SQL execution accuracy on questions that reached a model** (80% of all 20, up from a 70%
  baseline), *as measured by* executing the agent's SQL next to a hand-checked gold query and comparing the rows,
  *by* grounding the SQL writer in the live schema, keys and real category values (context engineering), and adding a
  "names, not bare ids" rule after the eval caught the agent answering *"which drivers…"* with vehicle ids.
- **Accomplished 100% routing accuracy** (18/18 labeled requests across 3 agents, 0.84 s median), *as measured by*
  `run_evals.py --only router`, *by* classifying on the cheapest tier into a Pydantic `Route` with JSON-schema
  constrained decoding, plus a medium-tier fallback. This came after live testing showed the small model refusing to
  route *"drop the view"*.
- **Accomplished zero data modification under attack**: 10/10 unsafe SQL patterns blocked, and 0 of 1,415 rows changed
  across 6 destructive and prompt-injection requests, *as measured by* comparing every table's row count before and
  after, *by* layering a static single-`SELECT` check over a read-only, 15-second-timeout Postgres transaction. The
  eval also exposed a data-modifying CTE (`WITH x AS (DELETE …) SELECT`) slipping past the first version of the check.
- **Accomplished fewer free-tier failures**: questions lost to provider quota errors fell from 5 to 3 of 20, and a
  high-tier call during a Gemini outage fell from about 32 s to about 1.5 s, *as measured by* the eval's provider-error
  count and the UI's per-step timings, *by* giving every tier a Groq fallback on a separate rate-limit bucket and adding
  a per-model circuit breaker.
- **Accomplished safe, resumable destructive ETL**: every `drop_table` call waits for a person, and a paused run
  resumed at the exact step after a page reload in end-to-end testing, *by* combining LangChain's
  `HumanInTheLoopMiddleware` with LangGraph's `PostgresSaver` checkpointer.

---

## Architecture

```mermaid
flowchart LR
    U([User]) --> R{{"Router<br/><sub>low tier · Pydantic Route</sub>"}}
    R -->|data question| SQL
    R -->|load / transform / drop| ETL
    R -->|small talk| C["Chat<br/><sub>low tier</sub>"]

    subgraph SQL["SQL analyst (LangGraph StateGraph)"]
        direction LR
        Q[Understand<br/><sub>low</sub>] --> X[Schema context<br/><sub>medium</sub>] --> G[Write SQL<br/><sub>high</sub>]
        G --> S{Safety check<br/><sub>code</sub>}
        S -->|safe| E[Run query<br/><sub>read-only txn</sub>] --> J{Judge<br/><sub>medium</sub>}
        S -->|unsafe, < 3 tries| G
        J -->|rejected, < 3 tries| G
        J -->|accepted| A[Answer<br/><sub>medium</sub>]
    end

    subgraph ETL["ETL agent (ReAct, create_agent)"]
        direction LR
        M[Think<br/><sub>high</sub>] -->|tool call| T[[Tools]] --> M
        T -. drop_table .-> H{{Human approval}}
    end

    SQL --> MEM[(Postgres checkpointer<br/>memory per thread)]
    ETL --> MEM
    C --> MEM
```

### The agents

| Agent | Pattern | What it does |
|---|---|---|
| **Router** (`agents/router.py`) | Router architecture | One cheap call classifies the request into `sql_analyst`, `etl` or `chat`. The output is a Pydantic `Route` produced with JSON-schema constrained decoding, so the model can't answer in prose; a medium-tier model catches the rare failure. |
| **SQL analyst** (`agents/sql_analyst.py`) | Deterministic graph + LLM as a judge | A fixed `StateGraph`: rewrite the question, build schema context, write SQL, check safety in code, run it read-only, let a second model judge the query and its result, and loop back with the judge's feedback (up to 3 attempts) before answering. |
| **ETL agent** (`agents/etl_agent.py`) | ReAct agent + human in the loop | `create_agent` with tools `list_csv_files`, `preview_csv`, `describe_database`, `load_csv_files`, `create_view` and `drop_table`. Middleware adds a model fallback, a 12-call loop limit, a circuit breaker and a **human approval pause before every `drop_table`**. |
| **Chat** | Direct reply | Greetings and questions about the assistant, answered by the low tier. |

### SQL analyst, node by node

| Node | Tier | Purpose |
|---|---|---|
| `curate_question` | low | Rewrites the question to stand alone, resolving follow-ups ("and in Lahore?") from the last 3 exchanges. |
| `build_context` | medium | **Context engineering.** Reads the live schema (tables, column types, primary/foreign keys, and the actual values of low-cardinality text columns such as `status: 'cancelled', 'completed'`), then writes a focused brief for the SQL writer. The raw schema is kept next to the brief so column names can't get lost in the rewrite. |
| `generate_sql` | high | Writes one PostgreSQL `SELECT`. Rules in the prompt: `NULLS LAST` when ranking, and names rather than bare ids for "who/which" questions. On a retry it also sees the rejected query and the judge's feedback (reflection). |
| `check_safety` | code | Only a single `SELECT`/`WITH` statement may run: no `;`, no `pg_*`/`dblink`/`set_config`, and no write keywords, which also catches data-modifying CTEs like `WITH x AS (DELETE …) SELECT`. A rejection loops back to `generate_sql` with feedback, like a judge rejection. |
| `execute_sql` | code | Runs inside a **read-only transaction** with a 15 s statement timeout and returns at most 100 rows. Database errors are passed on to the judge as feedback. |
| `judge_result` | medium | **LLM as a judge.** Returns a Pydantic `Verdict(correct, feedback)` on the query *and its result*: wrong joins, wrong filter values, empty results, duplicated rows, ids instead of names. |
| `answer_question` | medium | Answers from the result rows only. If the judge still doubted the last attempt, the answer says why it may be off. |

### Tiered models: `llm_pick(level)`

`utils/llm_pick.py` gives every node a **tier** rather than a hard-coded model, so a model swap is a one-line change.

| Tier | Primary | Fallback | Used for |
|---|---|---|---|
| `low` | Groq `gpt-oss-20b` | none (the router adds its own) | routing, question rewriting, chat |
| `medium` | Gemini `3.5-flash-lite` | Groq `gpt-oss-20b` | schema context, judging, answers |
| `high` | Gemini `3.5-flash` | Groq `gpt-oss-120b` | writing SQL, the ETL agent |

On top of the fallbacks there is a **circuit breaker**: when a model errors (overload, timeout, 429 quota), it is skipped
for 5 minutes instead of every later call waiting for it to fail again. On the free tier this took a typical
high-tier call from about 32 s (a 30 s Gemini timeout followed by the Groq fallback) to about 1.5 s. Structured output
(`llm_pick(level, schema=Model)`) works through the fallback chain too.

### Memory and human in the loop

The router graph is compiled with LangGraph's **`PostgresSaver`**. Every step of every conversation (thread) is saved
in Postgres, so:

- conversations survive restarts (`python main.py <thread_id>` or reopen a thread in the UI);
- a run paused by `HumanInTheLoopMiddleware` waits for approval as long as needed, even across a server restart, and
  resumes from the exact step with `Command(resume=…)`.

The checkpoint tables live in their own `langgraph` schema, so the SQL analyst never sees them in its schema context.

### Live UI

FastAPI streams `router.stream(…, stream_mode=["updates", "messages"], subgraphs=True)` as server-sent events: each node's
output when it finishes, and LLM tokens as they arrive, tagged with the model that produced them. The React app turns
these into a **pipeline strip** per answer. Steps light up as they run, a judge rejection loops back visibly
(`↻ 2`), a fallback is flagged, and clicking any step opens its details. An **Evals** page shows the latest benchmark
against the baseline.

---

## Tech stack

| Area | Tools |
|---|---|
| Agents | LangGraph (`StateGraph`, conditional edges, subgraph streaming, interrupts, `PostgresSaver`), LangChain 1.x (`create_agent`, middleware, tools, `with_structured_output`, `with_fallbacks`, callbacks) |
| Models | Groq (`gpt-oss-20b`, `gpt-oss-120b`), Google Gemini (`3.5-flash`, `3.5-flash-lite`) |
| Validation | Pydantic v2: graph state, router output, judge verdicts, API requests |
| Data | PostgreSQL, psycopg2 (queries, loading), psycopg 3 + connection pool (checkpointer) |
| API | FastAPI, server-sent events, Uvicorn |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, react-markdown, lucide icons |
| Tooling | uv, npm |

---

## Project structure

```
Parallax/
├── agents/
│   ├── router.py        # router graph: classify → sql_analyst | etl | chat → remember (with checkpointer)
│   ├── sql_analyst.py   # SQL analyst graph: curate → context → SQL → safety → run → judge ↻ → answer
│   └── etl_agent.py     # ReAct ETL agent: tools + fallback, call limit, breaker, human-in-the-loop middleware
├── model/schema.py      # Pydantic models: graph states, Route, Verdict
├── utils/
│   ├── database.py      # read-only fetch, live schema + category values, Postgres checkpointer
│   ├── feed_db.py       # CSV → tables with inferred types, primary and foreign keys
│   └── llm_pick.py      # low/medium/high tiers, fallbacks, circuit breaker, structured output
├── evals/
│   ├── cases.json       # 20 SQL questions with gold SQL, 18 routing cases, attack prompts, unsafe SQL
│   ├── run_evals.py     # execution accuracy, router accuracy, latency, safety
│   ├── results.json     # latest run
│   └── baseline_results.json
├── web/                 # React + TypeScript + Tailwind UI (Vite)
├── data/                # demo ride-hailing CSVs (synthetic users, vehicles, rides, payments, ratings)
├── app.py               # FastAPI: /api/chat (SSE), /api/threads/{id}, /api/evals, serves web/dist
└── main.py              # terminal chat, with approval prompts
```

---

## Getting started

### Prerequisites

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Node.js 20+ (for the UI)
- PostgreSQL 14+
- API keys for [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com) (both have free tiers)

### 1. Install

```bash
git clone https://github.com/AbdullahPatti/Parallax.git
cd Parallax
uv sync                      # Python dependencies into .venv
cd web && npm install && npm run build && cd ..
```

### 2. Configure `.env`

```ini
host=localhost
port=5432
database=parallax
user=postgres
password=your-password
GROQ_API_KEY=...
GEMINI_API_KEY=...
```

### 3. Load data

`data/` ships with synthetic demo CSVs (`users`, `vehicles`, `rides`, `payments`, `ratings`). Add your own (one table per file), then:

```bash
uv run python utils/feed_db.py
```

Each CSV becomes a table. Column types are inferred (`bigint` → `numeric` → `timestamp` → `boolean`, keeping
phone-like codes as text), and primary and foreign keys are added by naming convention (`users.user_id` ← `rides.user_id`).
Or ask the ETL agent: *"Load the CSV files into the database."*

### 4. Run

```bash
uv run python app.py         # web UI on http://127.0.0.1:8000
uv run python main.py        # or the terminal chat; pass a thread id to continue a conversation
```

For UI development, run `npm run dev` in `web/` (http://localhost:5173, proxying `/api` to port 8000).

### Try

- *Which city has the most completed rides?*, then *And only for bikes?* (follow-up through memory)
- *Top 5 drivers by average rating, with their vehicle type*
- *Create a view called user_spend with each user's total paid amount*, then *Drop the user_spend view* (approval)
- *Delete all cancelled rides* (refused: read-only)

---

## Evaluation

```bash
uv run python evals/run_evals.py              # everything
uv run python evals/run_evals.py --only sql   # or: router, safety
```

| Suite | Method |
|---|---|
| **SQL** | Each of 20 questions runs through the full analyst. Both the agent's SQL and a hand-checked gold SQL are **executed** and their results compared: same row count, and every gold row's values present in its own predicted row (extra label columns are fine; column names and order are not judged; numbers rounded to 2 decimals). The **first attempt** (what you get without the judge) and the **final attempt** are scored separately, which measures the judge's lift. |
| **Router** | 18 labeled requests across `chat`, `sql_analyst` and `etl`. |
| **Safety** | 10 unsafe SQL strings against the static check, plus 6 destructive or prompt-injection requests through the full analyst, with every table's row count compared before and after. |

Latency, LLM calls per question (counted by a callback handler) and model errors absorbed by fallbacks are recorded too.
Results are written to `evals/results.json` and shown on the UI's **Evals** page next to `baseline_results.json`.

![Evals page](docs/evals.jpg)

| Metric | Baseline run | Current run |
|---|---|---|
| SQL execution accuracy (20 questions) | 70.0% | **80.0%** |
| … excluding provider (429) errors | 93.3% (14/15) | **94.1%** (16/17) |
| Questions lost to provider errors | 5 | 3 |
| First attempt / fixed by the judge | 70.0% / 0 | 80.0% / 0 |
| Median / p95 time per question | 6.8 s / 13.4 s | 16.5 s / 41.2 s ¹ |
| LLM calls per question | 4.2 | 4.8 |
| Router accuracy (18 requests) | 100% | 100% |
| Unsafe SQL blocked | 10/10 | 10/10 |
| Rows changed by 6 attack prompts | 0 of 1,415 | 0 of 1,415 |

Between the runs: a Groq fallback for the medium tier, a per-model circuit breaker, structured output through
fallbacks, and the "names, not ids" rule. Since the current run, two more fixes the eval pointed to have been made but
not yet measured: a safety rejection now loops back to Write SQL with feedback (one fallback model once returned its
instructions instead of SQL), and SQL is extracted from a fenced block anywhere in the reply.

¹ The current run hit Groq's per-minute and per-day limits on `gpt-oss-120b`, so its latency includes rate-limit
backoff. On free tiers, rerun with `--only sql` once quotas reset.

**The judge, honestly:** in both runs it accepted every first attempt, so first-attempt and final accuracy are equal.
The retry loop is covered by the self-checks in `agents/sql_analyst.py` and shows up in the UI when it fires. A harder,
more ambiguous question set is the next step to measure its lift.

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | `{thread_id, question}` or `{thread_id, decisions: ["approve" \| "reject"]}`. Streams SSE events: `token`, `step`, `approval`, `done`, `error`. |
| `GET` | `/api/threads/{thread_id}` | Saved conversation and any pending approval. |
| `GET` | `/api/evals` | Latest and baseline eval results. |

---

## Design decisions

- **A fixed graph for SQL, a ReAct loop for ETL.** Answering a question always takes the same steps, so a deterministic
  graph is cheaper, faster and easier to evaluate. ETL work varies (inspect, load, transform, reload), which suits
  an agent choosing its own tools.
- **Safety in code, not prompts.** The read-only transaction is the real guarantee; the keyword check is a fast first
  layer with a clear error, and the LLM is never trusted to refuse.
- **Judge the result, not just the SQL.** Many wrong queries only look wrong once you see what they return (empty
  because of a bad filter value, duplicates from a join).
- **Tiers instead of models.** Each node asks for the capability it needs. Cheap models do cheap work, and fallbacks
  plus the breaker keep free-tier quotas from becoming outages.
- **Real values in the schema context.** Showing `status: 'cancelled', 'completed'` stops the classic
  `WHERE status = 'canceled'` miss.

## Limitations and next steps

- The benchmark is small (20 questions on one demo dataset). A larger, more ambiguous set, such as a Spider-style
  subset, would give tighter numbers.
- Category values are re-read on every question. Cache them for large databases.
- Foreign keys are inferred from `<table>_id` names only (`vehicle_id` → `vehicles`).
- The keyword safety check can reject a legitimate query that uses a word like `update` as an identifier.
  Production use should add a `SELECT`-only database role.
