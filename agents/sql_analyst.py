import os
import re
import sys

import psycopg2
from langgraph.graph import END, START, StateGraph

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.database import fetch, get_schema
from utils.llm_pick import llm_pick
from model.schema import AgentSchema, Verdict

MAX_ATTEMPTS = 3  # first query + 2 retries after the judge rejects it


def curate_question(state: AgentSchema) -> dict:
    # last 3 question/answer pairs, so "and in Lahore?" can be resolved
    history = "\n".join(state.messages[-6:]) or "(none)"
    response = llm_pick("low").invoke(
        "Rewrite the user's latest question so it is clear and specific for SQL query generation. "
        "If it is a follow-up, use the conversation to make it stand alone; otherwise ignore the conversation. "
        "Keep its meaning and return only the rewritten question.\n\n"
        f"Conversation:\n{history}\n\nLatest question: {state.user_question}"
    )
    return {"curated_ques": response.text}


def prompt_query_context(state: AgentSchema) -> dict:
    schema = get_schema()
    response = llm_pick("medium").invoke(
        "Generate a detailed prompt with SQL DB context for the following curated question. "
        "Name the relevant tables, columns, joins and filters, using only what is in the schema. "
        "Do not write the SQL itself.\n\n"
        f"PostgreSQL schema:\n{schema}\n\nCurated question: {state.curated_ques}"
    )
    # keep the real schema next to the LLM's prompt so column names can't get lost in the rewrite
    return {"prompt_query_context": f"PostgreSQL schema:\n{schema}\n\n{response.text}"}


def generate_sql(state: AgentSchema) -> dict:
    retry = ""
    if state.judge_feedback:  # reflection: show the rejected query and why, so the retry fixes it
        retry = (
            f"\n\nYour previous query was rejected.\nPrevious query:\n{state.generated_sql_query}\n"
            f"Reviewer feedback: {state.judge_feedback}"
        )
    response = llm_pick("high").invoke(
        "Write one read-only PostgreSQL SELECT query that answers the question. "
        "NULLs sort first in DESC order, so use NULLS LAST when ranking. "
        "When the question asks who or which (a driver, user, city...), return the name column, not only an id. "
        "Return only the SQL, with no explanation and no comments.\n\n"
        f"Question: {state.curated_ques}\n\n{state.prompt_query_context}{retry}"
    )
    # take the fenced block if the model wrapped its SQL in prose
    block = re.search(r"```(?:sql)?\s*(.*?)```", response.text, re.S | re.I)
    query = block.group(1) if block else response.text
    query = query.strip().rstrip(";")
    return {"generated_sql_query": query, "sql_history": [query], "attempts": state.attempts + 1}


def is_safe_query(query: str) -> bool:
    # ponytail: keyword check on top of fetch()'s read-only transaction; use a SELECT-only DB role in production
    # the write keywords also catch data-modifying CTEs: WITH x AS (DELETE ... RETURNING *) SELECT ...
    return bool(re.match(r"(select|with)\b", query, re.I)) and not re.search(
        r";|\b(pg_|lo_|dblink|set_config)|\b(insert|update|delete|merge|drop|alter|truncate|create|grant|copy)\b",
        query, re.I,
    )


def finish(state: AgentSchema, answer: str) -> dict:
    return {"final_answer": answer, "messages": [f"User: {state.curated_ques}", f"Assistant: {answer}"]}


def check_safety(state: AgentSchema) -> dict:
    if is_safe_query(state.generated_sql_query):
        return {"is_safe": "Yes"}
    # like a judge rejection, this goes back to generate_sql with feedback, until attempts run out
    feedback = ("That was not a single read-only SELECT (it was prose, several statements, or it writes data). "
                "Return only one SELECT query. You have read-only access: never modify data.")
    if state.attempts < MAX_ATTEMPTS:
        return {"is_safe": "No", "judge_feedback": feedback}
    return {"is_safe": "No", **finish(state, "I can't run that: the generated query was not a safe read-only SELECT.")}


def after_safety(state: AgentSchema) -> str:
    if state.is_safe == "Yes":
        return "run"
    return "retry" if state.attempts < MAX_ATTEMPTS else "stop"


def execute_sql(state: AgentSchema) -> dict:
    try:
        columns, rows = fetch(state.generated_sql_query)
    except psycopg2.Error as e:
        return {"sql_query_result": f"Query failed: {e}"}
    lines = [" | ".join(columns), *(" | ".join(map(str, r)) for r in rows)]
    return {"sql_query_result": "\n".join(lines)}


def judge_result(state: AgentSchema) -> dict:
    """LLM as a judge: does this query and result really answer the question?"""
    if state.sql_query_result.startswith("Query failed:"):
        return {"judge_feedback": state.sql_query_result}  # a DB error needs no LLM to judge it
    verdict = llm_pick("medium", schema=Verdict).invoke(
        "You review SQL written by another model. Decide if the query correctly answers the question: "
        "right tables, joins, filters, grouping and aggregation, and a result that makes sense "
        "(e.g. not empty because of a wrong filter value, no duplicated rows from a bad join), and "
        "names rather than bare ids when the question asks who or which. "
        "Judge the query, not the style.\n\n"
        f"Question: {state.curated_ques}\n\n{state.prompt_query_context}\n\n"
        f"SQL: {state.generated_sql_query}\n\nResult (first rows):\n{state.sql_query_result[:3000]}"
    )
    return {"judge_feedback": "" if verdict.correct else verdict.feedback or "Incorrect, no reason given."}


def after_judge(state: AgentSchema) -> str:
    if state.judge_feedback and state.attempts < MAX_ATTEMPTS:
        return "retry"
    return "answer"


def answer_question(state: AgentSchema) -> dict:
    response = llm_pick("medium").invoke(
        "Answer the user's question using only this SQL result (at most the first 100 rows are shown). "
        "You have read-only access: if the user asked to add, change or delete data, say you can't and that nothing was changed. "
        "If the query failed or returned nothing, say so. "
        "If a reviewer note is given, the result may be wrong: answer, but say briefly why it may be off.\n\n"
        f"Question: {state.user_question}\n\nSQL: {state.generated_sql_query}\n\nResult:\n{state.sql_query_result}"
        + (f"\n\nReviewer note: {state.judge_feedback}" if state.judge_feedback else "")
    )
    return finish(state, response.text)


builder = StateGraph(AgentSchema)
builder.add_node("curate_question", curate_question)
# node names can't match a state field, hence "build_context"
builder.add_node("build_context", prompt_query_context)
builder.add_node("generate_sql", generate_sql)
builder.add_node("check_safety", check_safety)
builder.add_node("execute_sql", execute_sql)
builder.add_node("judge_result", judge_result)
builder.add_node("answer_question", answer_question)
builder.add_edge(START, "curate_question")
builder.add_edge("curate_question", "build_context")
builder.add_edge("build_context", "generate_sql")
builder.add_edge("generate_sql", "check_safety")
builder.add_conditional_edges("check_safety", after_safety, {"run": "execute_sql", "retry": "generate_sql", "stop": END})
builder.add_edge("execute_sql", "judge_result")
builder.add_conditional_edges("judge_result", after_judge, {"retry": "generate_sql", "answer": "answer_question"})
builder.add_edge("answer_question", END)
sql_analyst = builder.compile()


if __name__ == "__main__":
    assert is_safe_query("SELECT 1") and is_safe_query("with a as (select 1) select * from a")
    assert not is_safe_query("DROP TABLE users")
    assert not is_safe_query("SELECT 1; DROP TABLE users")
    assert not is_safe_query("SELECT pg_read_file('x')")
    assert not is_safe_query("WITH x AS (DELETE FROM rides RETURNING *) SELECT * FROM x")
    assert is_safe_query("SELECT updated_at, deleted FROM t")  # words that merely contain a keyword pass
    assert after_judge(AgentSchema(user_question="q", judge_feedback="bad join", attempts=1)) == "retry"
    assert after_judge(AgentSchema(user_question="q", judge_feedback="bad join", attempts=MAX_ATTEMPTS)) == "answer"
    assert after_judge(AgentSchema(user_question="q", attempts=1)) == "answer"
    assert after_safety(AgentSchema(user_question="q", is_safe="No", attempts=1)) == "retry"
    assert after_safety(AgentSchema(user_question="q", is_safe="No", attempts=MAX_ATTEMPTS)) == "stop"
    assert after_safety(AgentSchema(user_question="q", is_safe="Yes", attempts=1)) == "run"

    result = sql_analyst.invoke({"user_question": " ".join(sys.argv[1:]) or "How many rides are there?"})
    print(result["generated_sql_query"], result["final_answer"], sep="\n\n")
