"""The classic RAG with its measures: same answers, no network."""
import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import generate
from agent import config, trace
from agent.classic import ask_classic

CHUNK = {"text": "EU rule: 250 euros", "metadata": {
    "jurisdiction": "EU", "source_file": "eu.pdf", "page_start": 3, "page_end": 3}}


@pytest.fixture(autouse=True)
def retrieve(monkeypatch, no_keys):
    fake = MagicMock(return_value={"chunks": [CHUNK], "jurisdictions": ["EU"], "answerable": True})
    monkeypatch.setattr(generate, "retrieve", fake)
    return fake


def groq_client(text="It is 250 euros 【1†L1】."):
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=900, completion_tokens=40))
    return client


def calls(client):
    return client.chat.completions.create.call_args_list


def test_same_request_and_same_answer_as_generate(retrieve):
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    direct, metered = groq_client(), groq_client()
    expected = generate.answer("How much?", jurisdictions=["EU"], history=history, llm=direct)
    result = ask_classic("How much?", ["EU"], history, metered)
    assert result.pop("latency_s") >= 0
    assert result.pop("usage") == {"input_tokens": 900, "output_tokens": 40, "llm_calls": 1, "wait_s": 0}
    assert result == expected and result["sources"][0]["number"] == 1
    assert calls(metered) == calls(direct)
    assert retrieve.call_args_list[0] == retrieve.call_args_list[1]


def test_no_llm_call_when_it_is_not_needed(retrieve):
    # llm=None and no key: creating a client would raise SystemExit
    about = ask_classic("What can you do?")
    retrieve.return_value["answerable"] = False
    refusal = ask_classic("Pasta recipe?")
    assert about["answer"] == generate.ABOUT and refusal["answer"] == generate.REFUSAL
    for result in (about, refusal):
        assert result["usage"] == {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "wait_s": 0}


def test_default_client_is_the_one_of_generate(monkeypatch):
    client = groq_client()
    monkeypatch.setattr(generate, "client", lambda: client)
    assert ask_classic("How much?")["usage"]["llm_calls"] == 1 and len(calls(client)) == 1


def test_errors_are_not_hidden():
    with pytest.raises(SystemExit):
        ask_classic("How much?")
    client = groq_client()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        ask_classic("How much?", llm=client)


@pytest.fixture
def spans(monkeypatch, request):
    from langfuse import Langfuse
    key = f"pk-{request.node.name}"  # the SDK keeps the first exporter of each key
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    exporter = InMemorySpanExporter()
    Langfuse(public_key=key, secret_key="sk", span_exporter=exporter)
    return exporter


def test_langfuse_gets_one_trace_per_question(spans):
    ask_classic("How much?", llm=groq_client(), session_id="session-7")
    trace.flush_langfuse()
    generation, parent = spans.get_finished_spans()
    assert (parent.name, parent.parent) == ("classic-rag", None)
    assert generation.parent.span_id == parent.context.span_id
    assert generation.context.trace_id == parent.context.trace_id
    assert parent.attributes["langfuse.observation.input"] == "How much?"
    assert parent.attributes["langfuse.observation.output"] == "It is 250 euros [1]."
    assert {s.attributes["session.id"] for s in (parent, generation)} == {"session-7"}
    assert generation.attributes["langfuse.observation.type"] == "generation"
    assert generation.attributes["langfuse.observation.model.name"] == config.MODEL
    assert json.loads(generation.attributes["langfuse.observation.usage_details"]) == {
        "input": 900, "output": 40}


def test_langfuse_shows_a_failed_question(spans):
    client = groq_client()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        ask_classic("How much?", llm=client)
    trace.flush_langfuse()
    [parent] = spans.get_finished_spans()
    assert parent.attributes["langfuse.observation.level"] == "ERROR"


@pytest.mark.parametrize("method", ["start_observation", "end"])
def test_langfuse_failure_is_harmless(spans, monkeypatch, method):
    import langfuse
    broken = MagicMock(side_effect=RuntimeError("langfuse is broken"))
    owner = langfuse.Langfuse if method == "start_observation" else langfuse.LangfuseSpan
    monkeypatch.setattr(owner, method, broken)
    client = groq_client()
    assert ask_classic("How much?", llm=client)["answer"] == "It is 250 euros [1]."
    assert broken.called and len(calls(client)) == 1


def test_langfuse_unreachable_does_not_slow_the_answer(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-classic-offline")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    ask_classic("How much?", llm=groq_client())  # loads the library
    start = time.perf_counter()
    assert ask_classic("How much?", llm=groq_client())["answer"] == "It is 250 euros [1]."
    assert time.perf_counter() - start < 2
