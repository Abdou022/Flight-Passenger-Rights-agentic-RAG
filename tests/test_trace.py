"""Local JSONL trace and Langfuse callbacks."""
import json
import time

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent import config, trace
from agent.graph import FlightAgent
from fake_groq import ALLOWED, PASS, FakeGroq, tool_call

SCRIPT = [ALLOWED, [tool_call("documents", query="q", jurisdiction="EU")], "250 euros [D1].", PASS]


def ask(thread_id="t"):
    agent = FlightAgent(llm=FakeGroq(*SCRIPT).llm())
    return agent.ask("How much?", thread_id), agent


def test_one_line_per_question(tools):
    result, _ = ask()
    ask()
    lines = (config.TRACE_DIR / "agent.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    line = json.loads(lines[0])
    assert (line["question"], line["thread_id"], line["answer"]) == ("How much?", "t", result["answer"])
    assert line["steps"] == result["trace"] and line["usage"] == result["usage"] and line["timestamp"]
    step = line["steps"][2]
    assert (step["node"], step["tool"], step["source_ids"]) == ("tools", "documents", ["D1"])
    assert step["input"] == {"query": "q", "jurisdiction": "EU"} and step["latency_s"] >= 0
    assert "SECRET REASONING" not in lines[0]


def test_disk_error_does_not_break_the_answer(tools, monkeypatch, tmp_path):
    (tmp_path / "file").touch()
    monkeypatch.setattr(config, "TRACE_DIR", tmp_path / "file")
    assert ask()[0]["error"] is None


def test_observations_are_short():
    assert len(trace.step("tools", 0, "x" * 5000)["observation"]) < 400


@pytest.mark.parametrize("public, secret", [("", ""), ("pk", ""), ("", "sk"), (" ", "sk")])
def test_langfuse_is_off_without_both_keys(monkeypatch, public, secret):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    assert trace.langfuse_callbacks() == []
    trace.flush_langfuse()


def test_langfuse_gets_one_trace_per_question(tools, monkeypatch):
    from langfuse import Langfuse
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-memory")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    spans = InMemorySpanExporter()
    Langfuse(public_key="pk-memory", secret_key="sk", span_exporter=spans)  # reused by the agent
    for _ in range(2):
        ask("session-7")[1].close()
    finished = spans.get_finished_spans()
    assert len({s.context.trace_id for s in finished}) == 2
    assert {s.attributes["session.id"] for s in finished} == {"session-7"}
    assert {"flight-agent", "input_guard", "documents", "ChatGroq"} <= {s.name for s in finished}


def test_langfuse_unreachable_does_not_slow_the_answer(tools, monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-offline")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    ask()  # loads the library
    result, agent = ask()
    assert result["error"] is None and result["latency_s"] < 2
    start = time.perf_counter()
    agent.close()
    assert time.perf_counter() - start < config.LANGFUSE_TIMEOUT_S + 2
