import sys

from agents.sql_analyst import sql_analyst


def main():
    sys.stdout.reconfigure(errors="replace")  # Windows consoles can't print every character an LLM returns
    print("Ask about your data (type 'exit' to quit).")
    messages = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        try:
            result = sql_analyst.invoke({"user_question": question, "messages": messages})
        except Exception as e:  # rate limit, network or database error: keep the chat alive
            print(f"Error: {e}")
            continue
        messages = result["messages"]
        print(f"\nSQL:\n{result['generated_sql_query']}\n\nAnswer: {result['final_answer']}")


if __name__ == "__main__":
    main()
