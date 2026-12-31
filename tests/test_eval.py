"""The evaluation scripts: no key, no network, results in a temporary folder."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import generate
import report
import run_eval
from agent.graph import FlightAgent
from fake_groq import ALLOWED, PASS, FakeGroq, api_error, tool_call

ALL = ["classic", "documents", "full"]
QUESTIONS = [
    {"id": "q01", "category": "documents", "complex": False, "configs": ALL,
     "question": "Large airline?", "expected": "700"},
    {"id": "q02", "category": "memory", "complex": True, "configs": ALL, "follows": "q01",
     "question": "And a small one?", "expected": "250"},
    {"id": "q03", "category": "sql", "complex": True, "configs": ["classic", "full"],
     "question": "Most cancelled?", "expected": "Lufthansa"},
]
RATE_LIMIT = api_error(groq.RateLimitError, 429)
SEARCH = [tool_call("documents", query="late", jurisdiction="CA")]


@pytest.fixture
def files(monkeypatch, tmp_path, tools):
    """Three questions and an empty results folder. `tools` also blanks the keys."""
    path = tmp_path / "questions.jsonl"
    run_eval.write_jsonl(path, QUESTIONS, "w")
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(run_eval, "QUESTIONS_PATH", path)
    monkeypatch.setattr(run_eval, "ANSWERS_PATH", results / "answers.jsonl")
    monkeypatch.setattr(report, "QUESTIONS_PATH", path)
    monkeypatch.setattr(report, "RESULTS_DIR", results)
    chunk = {"text": "CAD 700", "metadata": {
        "jurisdiction": "Canada", "source_file": "canada.pdf", "page_start": 3, "page_end": 3}}
    monkeypatch.setattr(generate, "retrieve", lambda *a, **k: {
        "chunks": [chunk], "jurisdictions": [], "answerable": True})
    return results


def classic_client(*replies):
    """A raw Groq client: each reply is a text, or an exception to raise."""
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        r if isinstance(r, Exception) else SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=r))],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=40)) for r in replies]
    return client


def start(monkeypatch, *args, **runners):
    """Run the script with these fake runners. Returns the message of an early stop, if any."""
    monkeypatch.setattr(run_eval, "start_runners", lambda names: runners)
    try:
        run_eval.main(list(args))
    except SystemExit as e:
        return e.code


def saved():
    return [(row["config"], row["id"]) for row in run_eval.read_jsonl(run_eval.ANSWERS_PATH)]


# ---- run_eval.py ----

def test_order_and_dry_run_without_key(files, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "start_runners", MagicMock(side_effect=AssertionError))
    run_eval.main(["--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "8 of 8 runs to do"
    assert [tuple(line.split()[:2]) for line in lines[1:]] == [
        ("classic", "q01"), ("documents", "q01"), ("full", "q01"),
        ("classic", "q02"), ("documents", "q02"), ("full", "q02"),
        ("classic", "q03"), ("full", "q03")]
    assert not run_eval.ANSWERS_PATH.exists()


def test_missing_key_stops_before_anything(files):
    with pytest.raises(SystemExit, match="GROQ_API_KEY is missing"):
        run_eval.main([])


def test_classic_resumes_with_its_history(files, monkeypatch):
    client = classic_client("It is 700 [1].", RATE_LIMIT)
    message = start(monkeypatch, "--configs", "classic", classic=client)
    assert "rate limit" in message and "with the same options" in message
    assert saved() == [("classic", "q01")]

    client = classic_client("It is 250 [1].", "Lufthansa.")  # a new process: only what remains
    assert start(monkeypatch, "--configs", "classic", classic=client) is None
    assert saved() == [("classic", "q01"), ("classic", "q02"), ("classic", "q03")]
    follow_up, other = [c.kwargs["messages"] for c in client.chat.completions.create.call_args_list]
    assert follow_up[1:3] == [{"role": "user", "content": "Large airline?"},
                              {"role": "assistant", "content": "It is 700 [1]."}]
    assert len(other) == 2  # q03 does not follow anything

    row = run_eval.read_jsonl(run_eval.ANSWERS_PATH)[0]
    assert row["usage"]["input_tokens"] == 900 and row["sources"][0]["text"] == "CAD 700"
    assert row["active_s"] == row["latency_s"] and row["run_at"].endswith("+00:00")


def test_agent_memory_is_the_same_after_a_restart(files, monkeypatch, tools):
    first = [ALLOWED, [tool_call("sql", question="?")] + SEARCH, "It is 700 [D1][S1].", PASS]
    second = [ALLOWED, "It is 250.", PASS]
    one_process = FakeGroq(*first, *second)
    start(monkeypatch, "--configs", "full", "--ids", "q01", "q02",
          full=FlightAgent(llm=one_process.llm()))
    assert saved() == [("full", "q01"), ("full", "q02")]
    assert "fictional" in run_eval.read_jsonl(run_eval.ANSWERS_PATH)[0]["answer"]

    run_eval.ANSWERS_PATH.unlink()
    before, after = FakeGroq(*first), FakeGroq(*second)
    start(monkeypatch, "--configs", "full", "--ids", "q01", full=FlightAgent(llm=before.llm()))
    start(monkeypatch, "--configs", "full", "--ids", "q01", "q02", full=FlightAgent(llm=after.llm()))
    assert saved() == [("full", "q01"), ("full", "q02")]
    assert len(after.requests) == 3  # the first question was not asked again
    assert "It is 700" in after.prompt(1)
    assert [r["messages"] for r in after.requests] == [r["messages"] for r in one_process.requests[4:]]


def test_spoiled_answers_are_not_saved(files, monkeypatch, tools, capsys):
    # The check of the draft fails: the agent answers, but not as it should
    fake = FakeGroq(ALLOWED, "It is 700.", api_error(groq.InternalServerError, 500),
                    ALLOWED, "Lufthansa.", PASS)
    assert start(monkeypatch, "--configs", "full", full=FlightAgent(llm=fake.llm())) is None
    assert saved() == [("full", "q03")]
    out = capsys.readouterr().out
    assert "q01  FAILED, not saved: check failed (InternalServerError)" in out
    assert "q02  skipped: it needs the answer to q01 first" in out
    assert "1 of 3 runs are done" in out

    # Rate limit inside the SQL tool
    tools.sql.return_value = {"ok": False, "results": [], "sources": [],
                              "error": "RateLimitError: Error code: 429"}
    fake = FakeGroq(ALLOWED, [tool_call("sql", question="?")], "I cannot say.", PASS)
    agent = FlightAgent(llm=fake.llm())
    assert "rate limit" in start(monkeypatch, "--configs", "full", full=agent)
    assert saved() == [("full", "q03")]


def test_two_failures_in_a_row_stop_the_run(files, monkeypatch):
    broken = api_error(groq.InternalServerError, 500)
    client = classic_client(broken, broken, "never asked")
    message = start(monkeypatch, "--configs", "classic", "--ids", "q01", "q03", classic=client)
    assert "2 failures in a row" in message and saved() == []
    agent = FlightAgent(("documents",), llm=FakeGroq(broken).llm())  # result["error"]
    start(monkeypatch, "--configs", "documents", "--ids", "q01", documents=agent)
    assert saved() == []


def test_redo_replaces_the_answer_and_its_follow_ups(files, monkeypatch):
    start(monkeypatch, "--configs", "classic", classic=classic_client("a", "b", "c"))
    client = classic_client("new a", RATE_LIMIT)
    message = start(monkeypatch, "--configs", "classic", "--ids", "q01", "--redo", classic=client)
    assert "without --redo" in message
    rows = run_eval.read_jsonl(run_eval.ANSWERS_PATH)
    assert [(r["id"], r["answer"]) for r in rows] == [("q03", "c"), ("q01", "new a")]


# ---- report.py ----

def answer(config, question_id, text="Yes", active_s=1.0, tokens=100):
    return {"id": question_id, "config": config, "question": "?", "answer": text, "active_s": active_s,
            "usage": {"input_tokens": tokens, "output_tokens": 10, "llm_calls": 2, "wait_s": 4},
            "run_at": "2026-12-30T10:00:00+00:00"}


def fill(files, marks, delimiter=";"):
    """Write (correctness, relevance, hallucination) in the sheet, as the user does."""
    path = files / "scores.csv"
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter=";"))
    for row in rows:
        row.update(zip(report.CRITERIA, marks.get((row["config"], row["id"]), ("", "", ""))))
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, report.COLUMNS, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def sheet(files):
    report.main(["--sheet"])
    with open(files / "scores.csv", encoding="utf-8-sig", newline="") as file:
        return {(r["config"], r["id"]): r for r in csv.DictReader(file, delimiter=";")}


@pytest.mark.parametrize("delimiter", [",", ";"])  # Excel may write either
def test_sheet_keeps_the_scores(files, delimiter):
    text = "- It is €700,\nor \u201c600\u201d; see 【1】"
    run_eval.write_jsonl(files / "answers.jsonl", [answer("classic", "q01", text),
                                                   answer("full", "q01", "Old")], "w")
    rows = sheet(files)
    assert rows["classic", "q01"]["expected"] == "700" and rows["classic", "q01"]["correctness"] == ""
    assert rows["classic", "q01"]["answer"] == "'" + text  # not read as a formula
    fill(files, {("classic", "q01"): (2, 1, 0), ("full", "q01"): (2, 2, 2)}, delimiter)

    run_eval.write_jsonl(files / "answers.jsonl", [answer("classic", "q01", text),
                                                   answer("full", "q01", "New"),
                                                   answer("classic", "q02")], "w")
    rows = sheet(files)
    assert [rows["classic", "q01"][c] for c in report.CRITERIA] == ["2", "1", "0"]
    assert rows["full", "q01"]["correctness"] == ""  # the answer is not the one that was scored
    assert ("classic", "q02") in rows


def test_summary_figures_on_the_common_questions(files, capsys):
    run_eval.write_jsonl(files / "answers.jsonl", [
        answer("classic", "q01", active_s=1), answer("documents", "q01", active_s=4),
        answer("full", "q01", active_s=6, tokens=2000),
        answer("classic", "q03", active_s=3), answer("full", "q03", active_s=10, tokens=4000),
        answer("classic", "q02", active_s=99)], "w")  # only classic has q02
    sheet(files)
    fill(files, {("classic", "q01"): (2, 2, 2), ("documents", "q01"): (2, 2, 1),
                 ("full", "q01"): (2, 2, 2), ("classic", "q03"): (0, 1, 2),
                 ("full", "q03"): (1, 2, 2), ("classic", "q02"): (2, 2, 2)})
    report.main([])
    text = (files / "summary.md").read_text(encoding="utf-8")
    part_a, part_b = text.split("## Comparison B")[0], text.split("## Comparison B")[1]
    assert "**Partial results:** 8 answers planned, 6 run, 6 scored." in text
    assert "with the same documents (1 questions)" in part_a
    assert "| Success, all questions | 1/1 (100%) | 0/1 (0%) |" in part_a
    assert "| Success, complex questions | - | - |" in part_a
    part_b = part_b.split("## Success by category")[0]
    for line in ("full agent (2 questions)", "| Correctness (0-2) | 1.00 | 1.50 |",
                 "| Success, all questions | 1/2 (50%) | 1/2 (50%) |",
                 "| Success, complex questions | 0/1 (0%) | 0/1 (0%) |",
                 "| Active time, mean (s) | 2.0 | 8.0 |", "| Input tokens, mean | 100 | 3,000 |",
                 "| Rate-limit wait, mean (s) | 4.0 | 4.0 |", "| LLM calls, mean | 2.0 | 2.0 |"):
        assert line in part_b
    assert "| sql | 0/1 (0%) | 0/1 (0%) |" in text
    assert "| q03 | sql, complex | ? | 0 / 1 / 2 | - | 1 / 2 / 2 |" in text
    assert all((files / name).stat().st_size > 0 for name in ("quality.png", "success.png", "cost.png"))


def test_invalid_and_missing_scores_are_named(files, capsys):
    run_eval.write_jsonl(files / "answers.jsonl",
                         [answer("classic", "q01"), answer("classic", "q02")], "w")
    sheet(files)
    fill(files, {("classic", "q01"): (3, 2, 2)})
    with pytest.raises(SystemExit, match="classic q01: correctness = '3'"):
        report.main([])
    fill(files, {("classic", "q01"): (2, 2, 2), ("classic", "q02"): (2, "", 2)})
    report.main([])
    assert "1 answers are not fully scored: classic q02" in capsys.readouterr().out
    assert "No question is scored" in (files / "summary.md").read_text(encoding="utf-8")


def test_only_api_failures_are_left_out():
    assert run_eval.find_failure({"error": "RateLimitError: 429"})
    assert not run_eval.find_failure({"error": "GraphRecursionError: limit", "trace": []})
