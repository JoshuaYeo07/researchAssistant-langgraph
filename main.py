import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver

from agent import build_graph

DB_PATH = Path(__file__).resolve().parent / "checkpoints.db"


def chat_loop(graph, thread_id: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.lower() in ("exit", "quit"):
            return
        try:
            result = graph.invoke({"messages": [("user", text)]}, config)
        except KeyboardInterrupt:
            return
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue
        print(f"Assistant: {result['messages'][-1].text}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Research assistant chat")
    parser.add_argument("--thread", default="default", help="conversation thread id")
    args = parser.parse_args(argv)
    if not os.getenv("GOOGLE_API_KEY"):
        print(
            "Error: GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        return 1

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), max_retries=2
    )
    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_graph(llm, checkpointer)
        print("Type 'exit' to quit.")
        chat_loop(graph, args.thread)
    return 0


if __name__ == "__main__":
    sys.exit(main())
