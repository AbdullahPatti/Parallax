"""Router: one LLM call classifies the request, then a specialist agent handles it."""
import os
import sys

from langgraph.graph import END, START, StateGraph

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.etl_agent import etl_agent
from agents.sql_analyst import sql_analyst
from model.schema import Route, RouterSchema
from utils.database import get_checkpointer
from utils.llm_pick import llm_pick


def history(state: RouterSchema) -> str:
    return "\n".join(state.messages[-6:]) or "(none)"  # last 3 exchanges: enough for follow-ups, cheap


def classify(state: RouterSchema) -> dict:
    # routing is a small classification task: the "low" model with a Pydantic schema is enough.
    # json_schema = constrained decoding, so it can't answer in prose; "medium" catches the rare failure
    # (a small model may refuse to route "drop the table", mistaking routing for doing it)
    classifier = llm_pick("low").with_structured_output(Route, method="json_schema").with_fallbacks(
        [llm_pick("medium", schema=Route)]
    )
    route = classifier.invoke(
        "You are a router. You never perform the request yourself; you only name the agent that will "
        "(that agent has its own safeguards). Route the user's latest request to one agent:\n"
        "- sql_analyst: questions answered by querying the data (counts, totals, rankings, lookups, trends).\n"
        "- etl: loading CSV files into the database, checking what files or tables exist, "
        "creating views, transforming data, or dropping/reloading tables and views.\n"
        "- chat: greetings, questions about this assistant, or anything that needs no data.\n\n"
        f"Conversation:\n{history(state)}\n\nLatest request: {state.user_question}"
    )
    return {"route": route}


def run_sql_analyst(state: RouterSchema) -> dict:
    result = sql_analyst.invoke({"user_question": state.user_question, "messages": state.messages})
    return {"final_answer": result["final_answer"], "details": f"SQL:\n{result['generated_sql_query']}"}


def run_etl(state: RouterSchema) -> dict:
    result = etl_agent.invoke(
        {"messages": [("user", f"Conversation so far:\n{history(state)}\n\nRequest: {state.user_question}")]}
    )
    tools = [m.name for m in result["messages"] if m.type == "tool"]
    return {"final_answer": result["messages"][-1].text, "details": f"Tools used: {', '.join(tools) or 'none'}"}


def run_chat(state: RouterSchema) -> dict:
    response = llm_pick("low").invoke(
        "You are Parallax, an assistant over a PostgreSQL database of ride-hailing data. "
        "You can answer questions about the data with SQL, and load or transform CSV data. "
        "Reply briefly.\n\n"
        f"Conversation:\n{history(state)}\n\nUser: {state.user_question}"
    )
    return {"final_answer": response.text, "details": ""}


def remember(state: RouterSchema) -> dict:
    return {"messages": [f"User: {state.user_question}", f"Assistant: {state.final_answer}"]}


builder = StateGraph(RouterSchema)
builder.add_node("classify", classify)
builder.add_node("sql_analyst", run_sql_analyst)
builder.add_node("etl", run_etl)
builder.add_node("chat", run_chat)
builder.add_node("remember", remember)
builder.add_edge(START, "classify")
# node names match Route.destination, so the decision is the edge
builder.add_conditional_edges("classify", lambda s: s.route.destination, ["sql_analyst", "etl", "chat"])
for node in ("sql_analyst", "etl", "chat"):
    builder.add_edge(node, "remember")
builder.add_edge("remember", END)
# the checkpointer is the memory: pass the same thread_id and the conversation continues
router = builder.compile(checkpointer=get_checkpointer())


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # Windows consoles can't print every character an LLM returns
    for question in sys.argv[1:] or ["hi, what can you do?", "how many completed rides are there?", "which csv files are loaded?"]:
        result = router.invoke({"user_question": question}, {"configurable": {"thread_id": "router-demo"}})
        print(f"[{result['route'].destination}] {result['route'].reason}\n{result.get('details', '')}\n{result['final_answer']}\n")
