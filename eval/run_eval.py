"""Run the evaluation questions with three configurations and save every answer.

Usage (from the project root):
    python eval/run_eval.py --dry-run            what remains to run (no key needed)
    python eval/run_eval.py                      run it; the same command continues later
    python eval/run_eval.py --ids q02 --redo     replace chosen results
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import groq

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))

from agent import config, guardrails, prompts, trace
from agent.classic import ask_classic
from agent.graph import FlightAgent
from agent.llm import get_groq_client, get_llm
from embed import embed_query, get_collection

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
ANSWERS_PATH = EVAL_DIR / "results" / "answers.jsonl"
CONFIGS = ("classic", "documents", "full")
MAX_FAILURES_IN_A_ROW = 2

# Names of the errors of the Groq SDK: RateLimitError, APITimeoutError...
GROQ_ERRORS = "|".join(name for name in groq.__all__ if name.endswith("Error"))
LLM_FAILURE = re.compile(rf"\b({GROQ_ERRORS})\b|check failed \(")


# ---- Files ----

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict], mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows)


# ---- What to run ----

def conversation(question: dict, questions: dict) -> list[str]:
    """Ids of the questions asked before this one in its conversation, oldest first."""
    if "follows" not in question:
        return []
    parent = questions[question["follows"]]
    return conversation(parent, questions) + [parent["id"]]


def select_runs(questions: dict, configs: list[str], ids: list[str] | None) -> list[tuple]:
    """The chosen (config, id) pairs, in file order, with the configurations side by side."""
    return [(name, q["id"]) for q in questions.values() for name in CONFIGS
            if name in configs and name in q["configs"] and (not ids or q["id"] in ids)]


def with_follow_ups(runs: list[tuple], questions: dict) -> list[tuple]:
    """Add the follow-ups of the chosen runs: they were asked after the old answer."""
    return [(name, i) for name, i in select_runs(questions, CONFIGS, None)
            if any((name, chosen) in runs for chosen in [i, *conversation(questions[i], questions)])]


# ---- Running ----

def start_runners(names: set[str]) -> dict:
    """Create the LLM client or agent of each configuration, and load what is slow to load.

    Stops here if something is missing: without it the answers would be wrong, not absent.
    """
    runners = {}
    if "classic" in names:
        runners["classic"] = get_groq_client()
    llm = get_llm()  # also loads .env
    if get_collection().count() == 0:
        raise RuntimeError("The document index is empty. Build it with: python src/embed.py")
    if "full" in names and not os.getenv("TAVILY_API_KEY", "").strip():
        raise RuntimeError("TAVILY_API_KEY is missing from .env: the full agent needs the web.")
    if "full" in names and not config.DB_PATH.is_file():
        raise RuntimeError("The flights database is missing. Build it with: python db/seed.py")
    embed_query("warm up")
    trace.langfuse_callbacks()  # its first import is slow
    if "documents" in names:
        runners["documents"] = FlightAgent(tools=("documents",), llm=llm)
    if "full" in names:
        runners["full"] = FlightAgent(llm=llm)  # starts the MCP server
    return runners


def restore_memory(agent: FlightAgent, thread_id: str, earlier: list[dict]) -> None:
    """After a restart, give the agent the turns it would remember, without any LLM call."""
    thread = {"configurable": {"thread_id": thread_id}}
    if agent.graph.get_state(thread).values:
        return  # the conversation started in this process
    turns = []
    for row in earlier:
        if row["trace"][-1]["node"] != "finalize":
            continue  # stopped by the input guard: the agent does not remember it
        # What finalize added for the reader is not in the memory
        text = row["answer"].removesuffix(f"\n\n{prompts.FICTIONAL}")
        text = text.removesuffix(f"\n\n{prompts.DISCLAIMER}")
        turns.append({"question": row["question"], "answer": guardrails.without_citations(text)})
    if turns:
        agent.graph.update_state(thread, {"turns": turns[-config.MEMORY_TURNS:]},
                                 as_node="finalize")


def ask(name: str, runner, question: str, earlier: list[dict], thread_id: str) -> dict:
    """Ask one question to one configuration, after the earlier turns of its conversation."""
    if name == "classic":
        history = [{"role": role, "content": row[field]} for row in earlier
                   for role, field in (("user", "question"), ("assistant", "answer"))]
        return ask_classic(question, history=history, llm=runner, session_id=thread_id)
    restore_memory(runner, thread_id, earlier)
    return runner.ask(question, thread_id)


def find_failure(result: dict) -> str:
    """The API failure that spoiled an answer, or "" if the answer counts.

    A failure of the agent itself (step limit, no usable reply) counts: it is a bad answer.
    """
    if LLM_FAILURE.search(result.get("error") or ""):
        return result["error"]
    return next((step["observation"] for step in result.get("trace", [])
                 if step["node"] in ("tools", "reflect") and LLM_FAILURE.search(step["observation"])),
                "")


def run(todo: list[tuple], questions: dict, done: dict, runners: dict) -> str:
    """Run and save each pair of `todo`. Returns why it stopped early, or ""."""
    failures = 0
    for name, question_id in todo:
        question = questions[question_id]
        earlier_ids = conversation(question, questions)
        missing = [i for i in earlier_ids if (name, i) not in done]
        if missing:
            print(f"{name:<9} {question_id}  skipped: it needs the answer to {missing[0]} first")
            continue

        earlier = [done[name, i] for i in earlier_ids]
        thread_id = f"eval-{name}-{(earlier_ids or [question_id])[0]}"
        try:
            result = ask(name, runners[name], question["question"], earlier, thread_id)
            failure = find_failure(result)
        except Exception as e:  # the classic RAG does not catch its errors
            failure = f"{type(e).__name__}: {e}"
        if failure:
            print(f"{name:<9} {question_id}  FAILED, not saved: {failure[:450]}")
            failures += 1
            if "RateLimitError" in failure:
                return "Groq's rate limit is reached."
            if failures == MAX_FAILURES_IN_A_ROW:
                return f"{failures} failures in a row."
            continue
        failures = 0

        usage = result["usage"]
        row = {"id": question_id, "config": name, "question": question["question"],
               "answer": result["answer"], "refused": result["refused"],
               "error": result.get("error"),
               "sources": result["sources"], "trace": result.get("trace", []), "usage": usage,
               "latency_s": result["latency_s"],
               "active_s": round(result["latency_s"] - usage["wait_s"], 3),
               "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        write_jsonl(ANSWERS_PATH, [row], "a")
        done[name, question_id] = row
        # A tool that failed is part of the result, but worth a look (no network, web quota...)
        broken = {s["tool"] for s in row["trace"] if s["observation"].startswith("error:")}
        print(f"{name:<9} {question_id}  {row['active_s']:5.1f} s + {usage['wait_s']:.1f} s wait, "
              f"{usage['input_tokens']} tokens in, {usage['output_tokens']} out, "
              f"{usage['llm_calls']} LLM calls"
              + (f"  (tool errors: {', '.join(sorted(broken))})" if broken else ""))
    return ""


def main(args: list[str] | None = None) -> None:
    sys.stdout.reconfigure(errors="replace", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=CONFIGS)
    parser.add_argument("--ids", nargs="+", metavar="ID", help="only these questions")
    parser.add_argument("--dry-run", action="store_true", help="print what remains to run")
    parser.add_argument("--redo", action="store_true",
                        help="delete the results of --ids and of their follow-ups, then run them")
    options = parser.parse_args(args)

    questions = {q["id"]: q for q in read_jsonl(QUESTIONS_PATH)}
    if unknown := set(options.ids or []) - set(questions):
        parser.error(f"unknown ids: {', '.join(sorted(unknown))}")
    if options.redo and not options.ids:
        parser.error("--redo needs --ids")

    done = {(row["config"], row["id"]): row for row in read_jsonl(ANSWERS_PATH)}
    runs = select_runs(questions, options.configs, options.ids)
    if options.redo:
        runs = with_follow_ups(runs, questions)
        done = {key: row for key, row in done.items() if key not in runs}
    todo = [key for key in runs if key not in done]

    print(f"{len(todo)} of {len(runs)} runs to do")
    if options.dry_run:
        for name, question_id in todo:
            print(f"{name:<9} {question_id}  {questions[question_id]['question']}")
        return
    if not todo:
        return

    runners = {}
    try:
        try:
            runners = start_runners({name for name, _ in todo})
        except RuntimeError as e:
            sys.exit(str(e))
        if options.redo:  # only now that everything is ready
            write_jsonl(ANSWERS_PATH, list(done.values()), "w")
        stopped = run(todo, questions, done, runners)
    finally:
        for name, runner in runners.items():
            if name != "classic":
                runner.close()
        trace.flush_langfuse()

    print(f"{sum(key in done for key in runs)} of {len(runs)} runs are done.")
    if stopped:
        again = "without --redo and --ids" if options.redo else "with the same options"
        sys.exit(f"Stopped: {stopped} Run it again later {again}: it continues from here.")


if __name__ == "__main__":
    main()
