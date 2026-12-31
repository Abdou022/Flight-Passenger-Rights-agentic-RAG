"""Rate-limit waits: the real Groq SDK and ChatGroq over a fake network."""
import json

import groq
import httpx
import pytest

from agent import config, guardrails, llm
from agent.graph import FlightAgent
from agent.tools import sql
from fake_groq import ALLOWED, PASS


@pytest.fixture
def network(monkeypatch, no_keys):
    """Plays a script, one item per HTTP request.

    number = 429 with this retry-after, None = 429 without it, httpx.Response = itself,
    str or dict = the model's reply. network.sleeps holds every sleep, the SDK's included.
    """
    class Network:
        def __init__(self):
            self.script, self.requests, self.sleeps = [], 0, []

        def handle(self, request):
            self.requests += 1
            item = self.script.pop(0)
            if isinstance(item, httpx.Response):
                return item
            if item is None or isinstance(item, (int, float)):
                headers = {} if item is None else {"retry-after": str(item)}
                return httpx.Response(429, headers=headers, json={"error": {"message": "slow down"}})
            text = item if isinstance(item, str) else json.dumps(item)
            return httpx.Response(200, json={
                "id": "1", "object": "chat.completion", "created": 1, "model": config.MODEL,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}})

    fake = Network()
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(httpx, "HTTPTransport", lambda: httpx.MockTransport(fake.handle))
    monkeypatch.setattr(llm.time, "sleep", fake.sleeps.append)
    llm.take_wait_s()
    return fake


def bad_generation():
    return httpx.Response(400, json={"error": {"message": "x", "code": "json_validate_failed"}})


def ask_raw():
    return llm.get_groq_client().chat.completions.create(
        model=config.MODEL, messages=[{"role": "user", "content": "Hi"}])


def ask_langchain():
    return llm.get_llm().invoke("Hi")


both_clients = pytest.mark.parametrize("ask", [ask_raw, ask_langchain])


@both_clients
def test_short_wait_then_success(network, ask):
    network.script = [7, 2.5, "Hello"]
    ask()
    assert network.sleeps == [7, 2.5] and network.requests == 3
    assert llm.take_wait_s() == 9.5
    assert llm.take_wait_s() == 0


@both_clients
@pytest.mark.parametrize("retry_after", [61, 3600, None, -1, "nan"])
def test_no_wait_when_it_is_too_long_or_unknown(network, ask, retry_after):
    header = {} if retry_after is None else {"retry-after": str(retry_after)}
    network.script = [httpx.Response(429, headers=header, json={}), "never read"]
    with pytest.raises(groq.RateLimitError):
        ask()
    assert network.requests == 1 and network.sleeps == [] and llm.take_wait_s() == 0


@both_clients
def test_retries_used_up(network, ask):
    network.script = [1] * 10
    with pytest.raises(groq.RateLimitError):
        ask()
    assert network.requests == 1 + config.LLM_MAX_RETRIES
    assert llm.take_wait_s() == config.LLM_MAX_RETRIES


@both_clients
def test_other_errors_keep_the_retries_of_the_sdk(network, ask):
    network.script = [httpx.Response(500, json={}), "Hello"]
    ask()
    assert network.requests == 2 and len(network.sleeps) == 1 and llm.take_wait_s() == 0


def test_http_client_keeps_the_settings_of_the_sdk(network):
    ours, default = llm._http_client(), groq.DefaultHttpxClient()
    assert (ours.timeout, ours.follow_redirects) == (default.timeout, default.follow_redirects)


def test_missing_key(no_keys):
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.get_groq_client()


def test_wait_goes_once_into_the_usage(network):
    network.script = [5, ALLOWED, ALLOWED]
    state = {"question": "Hi", "turns": []}
    chat = llm.get_llm()
    assert guardrails.check_question(chat, state)[1] == {
        "input_tokens": 10, "output_tokens": 1, "llm_calls": 1, "wait_s": 5}
    assert guardrails.check_question(chat, state)[1]["wait_s"] == 0


def test_wait_before_a_rejected_generation_is_kept(network):
    network.script = [5, bad_generation()]
    _, usage = guardrails.check_question(llm.get_llm(), {"question": "Hi", "turns": []})
    assert usage["wait_s"] == 5 and usage["llm_calls"] == 1


def test_agent_counts_the_waits_of_all_its_calls(network):
    agent = FlightAgent(tools=("documents",))
    network.script = [1, ALLOWED, 2, bad_generation(), 4, "Which route?", 8, PASS]
    result = agent.ask("Late flight", "t")
    assert result["error"] is None and result["usage"]["wait_s"] == 15
    assert [step["wait_s"] for step in result["trace"]] == [1, 6, 8, 0]


def test_wait_of_a_failed_question_does_not_leak_into_the_next(network):
    agent = FlightAgent(tools=("documents",))
    network.script = [3, ALLOWED, 5, 3600]
    failed = agent.ask("Late flight", "t")
    assert "rate limit" in failed["answer"] and failed["usage"]["wait_s"] == 8
    network.script = [9, "a call outside the agent"]
    ask_raw()
    network.script = [ALLOWED, "Which route?", PASS]
    assert agent.ask("Late flight", "t")["usage"]["wait_s"] == 0


def test_sql_tool_reports_its_waits_even_when_it_fails(network):
    network.script = [6, "CANNOT_ANSWER: no prices"]
    assert sql.query_flights("Price?")["usage"]["wait_s"] == 6
    network.script = [6, 3600]
    failed = sql.query_flights("Price?")
    assert failed["ok"] is False and failed["usage"]["wait_s"] == 6
