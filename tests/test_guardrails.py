"""Input guard and citation cleaning."""
import groq
import pytest

from agent import config, prompts
from agent.graph import FlightAgent
from agent.guardrails import clean_citations, without_citations
from fake_groq import ALLOWED, PASS, FakeGroq, api_error


def ask(question, *script):
    fake = FakeGroq(*script)
    return FlightAgent(tools=("documents",), llm=fake.llm()).ask(question, "t"), fake


@pytest.mark.parametrize("verdict, answer", [
    ("out_of_scope", prompts.OUT_OF_SCOPE), ("injection", prompts.INJECTION)])
def test_refusals_are_fixed_texts(no_keys, verdict, answer):
    result, fake = ask("Write a poem", {"verdict": verdict})
    assert result["answer"] == answer and result["refused"] is True
    assert result["sources"] == [] and len(fake.requests) == 1
    assert result["trace"][0]["observation"] == verdict and result["usage"]["llm_calls"] == 1


@pytest.mark.parametrize("unreadable", [
    "not JSON", {"verdict": "maybe"}, api_error(groq.BadRequestError, 400, "json_validate_failed")])
def test_unreadable_verdict_lets_the_question_through(no_keys, unreadable):
    result, _ = ask("My flight was late", unreadable, "Which route?", PASS)
    assert result["answer"] == "Which route?" and result["refused"] is False
    assert "unreadable" in result["trace"][0]["observation"]


def test_verdict_uses_a_strict_schema(no_keys):
    _, fake = ask("Hi", {"verdict": "injection"})
    schema = fake.requests[0]["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"]["additionalProperties"] is False
    assert schema["schema"]["required"] == ["verdict"]


def test_question_about_the_assistant_gets_the_fixed_description(no_keys):
    result, fake = ask("What can you do?", {"verdict": "about"})
    assert result["answer"] == prompts.ABOUT and result["refused"] is False
    assert len(fake.requests) == 1


def test_about_wording_in_a_real_question_reaches_the_agent(no_keys):
    result, _ = ask("What can you do if my flight is cancelled?", ALLOWED, "Which route?", PASS)
    assert result["answer"] == "Which route?"


def test_questions_answered_without_llm(no_keys):
    empty, fake = ask("  ")
    long, _ = ask("x" * (config.MAX_QUESTION_CHARS + 1))
    assert empty["answer"] == prompts.EMPTY_QUESTION and long["answer"] == prompts.TOO_LONG
    assert empty["refused"] and long["refused"] and not fake.requests


@pytest.mark.parametrize("text, expected", [
    ("a [D1].", "a [D1]."),
    ("a 【D1】.", "a [D1]."),
    ("a【D1†L1-L3】【S1】", "a[D1][S1]"),
    ("a [D1, S1; D1]", "a [D1][S1]"),
    ("a [D1, D9].", "a [D1]."),
    ("a [D9].", "a."),
    ("keep [this] and [1]", "keep [this] and [1]"),
])
def test_clean_citations(text, expected):
    sources = [{"id": "S1"}, {"id": "D1"}]
    cleaned, cited, removed = clean_citations(text, sources)
    assert cleaned == expected
    assert [s["id"] for s in cited] == [i for i in ("D1", "S1") if f"[{i}]" in expected]
    assert removed == (["D9"] if "D9" in text else [])


def test_memory_has_no_citation():
    assert without_citations("250 euros [D1][S1], or 400 [D2].") == "250 euros, or 400."
