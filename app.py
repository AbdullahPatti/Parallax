"""API for the web UI (web/). Build the UI once (cd web && npm install && npm run build), then run
python app.py and open http://127.0.0.1:8000. For UI development: npm run dev in web/ (port 5173)."""
import json
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import BaseMessage
from langgraph.types import Command, Interrupt
from pydantic import BaseModel

from agents.router import router

ROOT = Path(__file__).parent
app = FastAPI(title="Parallax")


class ChatRequest(BaseModel):
    thread_id: str
    question: str = ""
    decisions: list[Literal["approve", "reject"]] | None = None  # answer to a paused drop_table


def jsonable(v):
    """LangGraph updates hold messages, Pydantic models and interrupts: turn them into plain JSON."""
    if isinstance(v, BaseMessage):
        calls = [{"name": c["name"], "args": c["args"]} for c in getattr(v, "tool_calls", [])]
        return {"type": v.type, "name": v.name, "text": v.text, "tool_calls": calls}
    if isinstance(v, Interrupt):
        return v.value
    if isinstance(v, BaseModel):
        return v.model_dump()
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v if v is None or isinstance(v, (str, int, float, bool)) else str(v)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def run(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    if req.decisions:
        decisions = [{"type": "approve"} if d == "approve" else {"type": "reject", "message": "The user rejected this."}
                     for d in req.decisions]
        payload = Command(resume={"decisions": decisions})
    else:
        payload = {"user_question": req.question}
    start = time.perf_counter()
    try:
        # updates = each node's output when it finishes; messages = LLM tokens as they arrive.
        # subgraphs=True also streams the SQL analyst and ETL agent running inside the router's nodes.
        for ns, mode, data in router.stream(payload, config, stream_mode=["updates", "messages"], subgraphs=True):
            graph = ns[0].split(":")[0] if ns else "router"
            t = round(time.perf_counter() - start, 2)
            if mode == "messages":
                chunk, meta = data
                if chunk.text:
                    yield sse({"type": "token", "graph": graph, "node": meta.get("langgraph_node"),
                               "model": meta.get("ls_model_name"), "text": chunk.text, "t": t})
                continue
            for node, update in data.items():
                if node == "__interrupt__":
                    continue  # read once from the final state below, not from every nested graph
                if update is not None:  # middleware hooks that changed nothing
                    yield sse({"type": "step", "graph": graph, "node": node, "data": jsonable(update), "t": t})
        state = router.get_state(config)
        if state.interrupts:
            yield sse({"type": "approval", "requests": jsonable(state.interrupts[0])["action_requests"]})
        else:
            v = state.values
            yield sse({"type": "done", "route": jsonable(v.get("route")), "details": v.get("details", ""),
                       "answer": v.get("final_answer", ""), "t": round(time.perf_counter() - start, 2)})
    except Exception as e:  # rate limit, network or database error: show it, keep the server alive
        yield sse({"type": "error", "message": f"{type(e).__name__}: {e}"})


@app.post("/api/chat")
def chat(req: ChatRequest):
    return StreamingResponse(run(req), media_type="text/event-stream")


@app.get("/api/threads/{thread_id}")
def thread(thread_id: str):
    """Saved conversation from the Postgres checkpointer, plus a pending approval if the run is paused."""
    state = router.get_state({"configurable": {"thread_id": thread_id}})
    pending = jsonable(state.interrupts[0])["action_requests"] if state.interrupts else None
    return {"messages": state.values.get("messages", []), "pending": pending}


@app.get("/api/evals")
def evals():
    """Latest and baseline results of evals/run_evals.py."""
    def load(name):
        path = ROOT / "evals" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"current": load("results.json"), "baseline": load("baseline_results.json")}


# the built React app; registered last so /api routes win
if (ROOT / "web" / "dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web" / "dist", html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
