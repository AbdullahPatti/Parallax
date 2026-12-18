"""Terminal chat. Run: python main.py [thread_id]  (same thread_id = continue that conversation). Web UI: python app.py"""
import sys
from uuid import uuid4

from langgraph.types import Command

from agents.router import router


def ask_approval(interrupt) -> Command:
    """Human in the loop: show each gated tool call and ask y/n."""
    decisions = []
    for action in interrupt.value["action_requests"]:
        ok = input(f"\nApprove {action['name']}({action['args']})? [y/N] ").strip().lower() == "y"
        decisions.append({"type": "approve"} if ok else {"type": "reject", "message": "The user rejected this."})
    return Command(resume={"decisions": decisions})


def main():
    sys.stdout.reconfigure(errors="replace")  # Windows consoles can't print every character an LLM returns
    thread_id = sys.argv[1] if len(sys.argv) > 1 else uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}
    print(f"Thread {thread_id}. Ask about your data, or ask to load/transform CSVs (type 'exit' to quit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        payload = {"user_question": question}
        try:
            while "__interrupt__" in (result := router.invoke(payload, config)):
                payload = ask_approval(result["__interrupt__"][0])
        except Exception as e:  # rate limit, network or database error: keep the chat alive
            print(f"Error: {e}")
            continue
        print(f"\n[{result['route'].destination}] {result.get('details', '')}\n\nAnswer: {result['final_answer']}")


if __name__ == "__main__":
    main()
