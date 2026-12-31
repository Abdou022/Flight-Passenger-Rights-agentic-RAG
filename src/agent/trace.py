"""Trace of a question: local JSONL file, and Langfuse Cloud when its keys are set."""
import json
import logging
import os
import threading
from datetime import datetime, timezone

from dotenv import load_dotenv

from agent import config
from agent.llm import new_usage

logger = logging.getLogger(__name__)
_write_lock = threading.Lock()  # one line at a time when several sessions share the file


def step(node: str, latency_s: float, observation: str = "", *, tool: str | None = None,
         input: dict | None = None, source_ids: list[str] | None = None,
         usage: dict | None = None) -> dict:
    """One trace entry. It holds actions and results, never the model's reasoning."""
    if len(observation) > config.TRACE_TEXT_CHARS:
        observation = observation[:config.TRACE_TEXT_CHARS] + "..."
    return {"node": node, "tool": tool, "input": input, "observation": observation,
            "source_ids": source_ids or [], **(usage or new_usage()),
            "latency_s": round(latency_s, 3)}


def total_usage(steps: list[dict]) -> dict:
    """Tokens, LLM calls and waits of the whole question, SQL tool included."""
    return {key: round(sum(s[key] for s in steps), 3) for key in new_usage()}


def save(thread_id: str, question: str, result: dict) -> None:
    """Append one line to traces/agent.jsonl. A disk error is logged, never raised."""
    line = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": thread_id,
        "question": question[:config.MAX_QUESTION_CHARS],
        "answer": result["answer"],
        "refused": result["refused"],
        "error": result["error"],
        "steps": result["trace"],
        "usage": result["usage"],
        "latency_s": result["latency_s"],
    }
    try:
        text = json.dumps(line, ensure_ascii=False, default=str) + "\n"
        with _write_lock:
            config.TRACE_DIR.mkdir(parents=True, exist_ok=True)
            with open(config.TRACE_DIR / "agent.jsonl", "a", encoding="utf-8") as file:
                file.write(text)
    except (OSError, ValueError) as e:
        logger.warning("Trace not saved: %s", e)


def _langfuse_keys() -> tuple[str, str] | None:
    load_dotenv(config.ROOT / ".env")
    public = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return (public, secret) if public and secret else None


def _langfuse_client(keys: tuple[str, str]):
    """The SDK keeps one client per public key. It sends the data in the background."""
    from langfuse import Langfuse  # imported here: slow to load, and useless without keys

    return Langfuse(public_key=keys[0], secret_key=keys[1], timeout=config.LANGFUSE_TIMEOUT_S)


def langfuse_callbacks() -> list:
    """The callbacks to put in the graph config: empty when the Langfuse keys are not set."""
    keys = _langfuse_keys()
    if not keys:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        _langfuse_client(keys)
        return [CallbackHandler(public_key=keys[0])]
    except Exception as e:
        logger.warning("Langfuse tracing is off: %s", type(e).__name__)
        return []


def start_observation(name: str, session_id: str | None, parent=None, **fields):
    """Start one Langfuse observation by hand (the classic RAG has no LangChain callbacks).

    Without `parent` it starts a new trace. Returns None if Langfuse is off or fails.
    """
    keys = _langfuse_keys()
    if not keys:
        return None
    try:
        from langfuse import propagate_attributes

        with propagate_attributes(session_id=session_id):
            return (parent or _langfuse_client(keys)).start_observation(name=name, **fields)
    except Exception as e:
        logger.warning("Langfuse tracing failed: %s", type(e).__name__)
        return None


def end_observation(observation, **fields) -> None:
    """Complete an observation of start_observation. Does nothing if it is None."""
    if observation is None:
        return
    try:
        observation.update(**fields)
        observation.end()
    except Exception as e:
        logger.warning("Langfuse tracing failed: %s", type(e).__name__)


def flush_langfuse() -> None:
    """Send what is still waiting, without blocking for long if there is no network."""
    keys = _langfuse_keys()
    if not keys:
        return
    from langfuse import get_client

    thread = threading.Thread(target=lambda: get_client(public_key=keys[0]).flush(), daemon=True)
    thread.start()
    thread.join(config.LANGFUSE_TIMEOUT_S)
