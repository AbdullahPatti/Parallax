import os
import re
import sys

import psycopg2
from langgraph.graph import END, START, StateGraph

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.database import fetch, get_schema
from utils.llm_pick import llm_pick
from model.schema import AgentSchema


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
    response = llm_pick("high").invoke(
        "Write one read-only PostgreSQL SELECT query that answers the question. "
        "NULLs sort first in DESC order, so use NULLS LAST when ranking. "
        "Return only the SQL, with no explanation and no comments.\n\n"
        f"Question: {state.curated_ques}\n\n{state.prompt_query_context}"
    )
    query = re.sub(r"^```\w*\s*|\s*```$", "", response.text.strip())
    return {"generated_sql_query": query.strip().rstrip(";")}


def is_safe_query(query: str) -> bool:
    # ponytail: keyword check on top of fetch()'s read-only transaction; use a SELECT-only DB role in production
    return bool(re.match(r"(select|with)\b", query, re.I)) and not re.search(
        r";|\b(pg_|lo_|dblink|set_config)", query, re.I
    )


def finish(state: AgentSchema, answer: str) -> dict:
    return {"final_answer": answer, "messages": [f"User: {state.curated_ques}", f"Assistant: {answer}"]}


def check_safety(state: AgentSchema) -> dict:
    if is_safe_query(state.generated_sql_query):
        return {"is_safe": "Yes"}
    return {"is_safe": "No", **finish(state, "I can't run that: the generated query was not a safe read-only SELECT.")}


def execute_sql(state: AgentSchema) -> dict:
    try:
        columns, rows = fetch(state.generated_sql_query)
    except psycopg2.Error as e:
        return {"sql_query_result": f"Query failed: {e}"}
    lines = [" | ".join(columns), *(" | ".join(map(str, r)) for r in rows)]
    return {"sql_query_result": "\n".join(lines)}


def answer_question(state: AgentSchema) -> dict:
    response = llm_pick("medium").invoke(
        "Answer the user's question using only this SQL result (at most the first 100 rows are shown). "
        "You have read-only access: if the user asked to add, change or delete data, say you can't and that nothing was changed. "
        "If the query failed or returned nothing, say so.\n\n"
        f"Question: {state.user_question}\n\nSQL: {state.generated_sql_query}\n\nResult:\n{state.sql_query_result}"
    )
    return finish(state, response.text)


builder = StateGraph(AgentSchema)
builder.add_node("curate_question", curate_question)
# node names can't match a state field, hence "build_context"
builder.add_node("build_context", prompt_query_context)
builder.add_node("generate_sql", generate_sql)
builder.add_node("check_safety", check_safety)
builder.add_node("execute_sql", execute_sql)
builder.add_node("answer_question", answer_question)
builder.add_edge(START, "curate_question")
builder.add_edge("curate_question", "build_context")
builder.add_edge("build_context", "generate_sql")
builder.add_edge("generate_sql", "check_safety")
builder.add_conditional_edges("check_safety", lambda s: s.is_safe, {"Yes": "execute_sql", "No": END})
builder.add_edge("execute_sql", "answer_question")
builder.add_edge("answer_question", END)
sql_analyst = builder.compile()


if __name__ == "__main__":
    assert is_safe_query("SELECT 1") and is_safe_query("with a as (select 1) select * from a")
    assert not is_safe_query("DROP TABLE users")
    assert not is_safe_query("SELECT 1; DROP TABLE users")
    assert not is_safe_query("SELECT pg_read_file('x')")

    result = sql_analyst.invoke({"user_question": " ".join(sys.argv[1:]) or "How many rides are there?"})
    print(result["generated_sql_query"], result["final_answer"], sep="\n\n")
