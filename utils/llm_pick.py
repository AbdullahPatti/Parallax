from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()


def llm_pick(level: str):
    level = level.strip().lower()
    if level == "low":
        return ChatGroq(model="openai/gpt-oss-20b")
    if level == "medium":
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    if level == "high":
        # gemini-3.5-flash is often overloaded on free tier (503/504) -> fail fast, fall back to Groq
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash", timeout=30, max_retries=1).with_fallbacks(
            [ChatGroq(model="openai/gpt-oss-120b")]
        )
    raise ValueError(f"level must be low, medium or high, got {level!r}")


if __name__ == "__main__":
    import time

    for lvl in ("low", "medium", "high"):
        t = time.perf_counter()
        reply = llm_pick(lvl).invoke("In one sentence, what is a SQL JOIN?")
        print(f"[{lvl}] {time.perf_counter() - t:.1f}s: {reply.text}")
        assert reply.text.strip()
