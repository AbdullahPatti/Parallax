"""LLM tiers. low = fast and cheap, medium = context/judging/answers, high = writing SQL and running agents.
Each paid-for-by-free-tier model can fail (overload, timeout, 429 quota), so medium and high fall back to Groq,
and a circuit breaker skips a model that just failed instead of waiting on it again."""
import time

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

BREAKER_SECONDS = 300
_down_until: dict[str, float] = {}  # model name -> when to try it again


class _Breaker(BaseCallbackHandler):
    """Circuit breaker: once a model errors, skip it for BREAKER_SECONDS."""

    def __init__(self, model: str):
        self.model = model

    def on_llm_error(self, error, **kwargs):
        _down_until[self.model] = time.monotonic() + BREAKER_SECONDS


def is_down(model: str) -> bool:
    return time.monotonic() < _down_until.get(model, 0)


def _gemini(model: str, timeout: int):
    return ChatGoogleGenerativeAI(model=model, timeout=timeout, max_retries=1, callbacks=[_Breaker(model)])


def high_fallback():
    return ChatGroq(model="openai/gpt-oss-120b")


def llm_pick(level: str, fallback: bool = True, schema=None):
    """schema: a Pydantic class; returns validated objects instead of text, through the fallback too.
    fallback=False returns the bare primary model, e.g. for create_agent, which adds fallbacks as middleware."""
    level = level.strip().lower()
    if level == "low":
        primary, backup = ChatGroq(model="openai/gpt-oss-20b"), None
    elif level == "medium":
        # a different Groq model from high's fallback: Groq rate limits are per model, so the tiers don't starve each other
        primary, backup = _gemini("gemini-3.5-flash-lite", timeout=60), ChatGroq(model="openai/gpt-oss-20b")
    elif level == "high":
        # gemini-3.5-flash is often overloaded on free tier (503/504) -> fail fast, fall back to Groq
        primary, backup = _gemini("gemini-3.5-flash", timeout=30), high_fallback()
    else:
        raise ValueError(f"level must be low, medium or high, got {level!r}")
    if not fallback:
        return primary
    if backup and is_down(primary.model.removeprefix("models/")):
        primary, backup = backup, None
    if schema:
        primary = primary.with_structured_output(schema)
        backup = backup and backup.with_structured_output(schema)
    return primary.with_fallbacks([backup]) if backup else primary


if __name__ == "__main__":
    from pydantic import BaseModel

    _Breaker("gemini-3.5-flash").on_llm_error(TimeoutError())
    assert is_down("gemini-3.5-flash") and isinstance(llm_pick("high"), ChatGroq)
    _down_until.clear()
    assert not is_down("gemini-3.5-flash")

    class Answer(BaseModel):
        value: int

    assert llm_pick("medium", schema=Answer).invoke("What is 2 + 2?").value == 4
    for lvl in ("low", "medium", "high"):
        t = time.perf_counter()
        reply = llm_pick(lvl).invoke("In one sentence, what is a SQL JOIN?")
        print(f"[{lvl}] {time.perf_counter() - t:.1f}s: {reply.text}")
        assert reply.text.strip()
