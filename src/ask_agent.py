"""Ask the agent from the terminal.

Usage (from the project root):
    python src/ask_agent.py "your question"
    python src/ask_agent.py            (conversation: the agent remembers the last turns)
"""
import sys
import uuid

from agent.graph import FlightAgent


def describe(source: dict) -> str:
    if source["type"] == "document":
        return f"{source['jurisdiction']} - {source['file']} {source['pages']} - {source['heading_path']}"
    if source["type"] == "sql":
        return f"{source['row_count']} rows of {', '.join(source['tables'])} - {source['query']}"
    return f"{source['title']} - {source['url']} (read on {source['retrieved_on']})"


def show(result: dict) -> None:
    print(f"\n{result['answer']}\n")
    if result["error"]:
        print(f"Error: {result['error']}\n")
    if result["sources"]:
        print("Sources:")
    for source in result["sources"]:
        print(f"  [{source['id']}] {describe(source)}")
    print("Trace:")
    for n, step in enumerate(result["trace"], start=1):
        name = step["node"] + (f" {step['tool']} {step['input']}" if step["tool"] else "")
        text = " ".join(step["observation"].split())[:150]
        print(f"  {n}. {name}: {text} ({step['latency_s']:.1f} s)")
    usage = result["usage"]
    wait = f" (rate-limit wait: {usage['wait_s']:.1f} s)" if usage["wait_s"] else ""
    print(f"{usage['llm_calls']} LLM calls, {usage['input_tokens']} tokens in, "
          f"{usage['output_tokens']} out, {result['latency_s']:.1f} s{wait}")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")  # an old Windows console cannot show every character
    question = " ".join(sys.argv[1:])
    agent = FlightAgent()
    thread_id = str(uuid.uuid4())
    try:
        if question:
            show(agent.ask(question, thread_id))
            return
        print("Ask a question (empty line to quit).")
        while question := input("\n> ").strip():
            show(agent.ask(question, thread_id))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        agent.close()


if __name__ == "__main__":
    main()
