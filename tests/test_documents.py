import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

from agent.tools import documents as module
from agent.tools.documents import documents
from embed import CHROMA_DIR

CHUNK = {"id": "canada-001-01", "text": "Some rule", "similarity": 0.81234, "metadata": {
    "jurisdiction": "Canada", "source_file": "canada.pdf", "source_url": "https://example.org/c.pdf",
    "heading_path": "1. Introduction", "page_start": 3, "page_end": 4}}


@pytest.fixture
def retrieve(monkeypatch, tmp_path):
    """Replace the index and the retriever; the test chooses what retrieve returns."""
    fake = MagicMock(return_value={"chunks": [CHUNK], "jurisdictions": [], "answerable": True})
    monkeypatch.setattr(module, "retrieve", fake)
    monkeypatch.setattr(module, "CHROMA_DIR", tmp_path)
    collection = MagicMock()
    collection.count.return_value = 10
    monkeypatch.setattr(module, "get_collection", lambda: collection)
    fake.collection = collection
    return fake


def ask(jurisdiction="CA", query="hotel after a delay"):
    return documents.invoke({"query": query, "jurisdiction": jurisdiction})


@pytest.mark.parametrize("code, stored", [("EU", "EU"), ("UK", "UK"), ("CA", "Canada")])
def test_jurisdiction_is_always_passed(retrieve, code, stored):
    # The question names another jurisdiction: the explicit argument must win.
    ask(code, "rules in the EU, the UK and Canada")
    assert retrieve.call_args.kwargs["jurisdictions"] == [stored]


def test_results_and_sources(retrieve):
    out = ask()
    passage = {"text": "Some rule", "file": "canada.pdf", "pages": "pp.3-4",
               "heading_path": "1. Introduction", "score": 0.812}
    assert out == {"ok": True, "error": None, "results": [passage], "sources": [
        {"type": "document", "id": "canada-001-01", "jurisdiction": "Canada",
         "url": "https://example.org/c.pdf", **passage}]}


def test_below_floor(retrieve):
    retrieve.return_value["answerable"] = False
    assert ask() == {"ok": True, "results": [], "sources": [], "error": None}


def test_exception_is_reported(retrieve):
    retrieve.side_effect = RuntimeError("boom")
    out = ask()
    assert not out["ok"] and "boom" in out["error"]


def test_empty_index(retrieve):
    retrieve.collection.count.return_value = 0
    out = ask()
    assert not out["ok"] and "python src/embed.py" in out["error"]
    retrieve.assert_not_called()


def test_missing_index_is_not_created(retrieve, monkeypatch, tmp_path):
    monkeypatch.setattr(module, "CHROMA_DIR", tmp_path / "missing")
    monkeypatch.setattr(module, "get_collection", MagicMock(side_effect=AssertionError))
    out = ask()
    assert not out["ok"] and "python src/embed.py" in out["error"]


def test_invalid_jurisdiction_does_not_raise(retrieve):
    out = ask("France")
    assert not out["ok"] and "EU, UK or CA" in out["error"]


def test_parallel_calls_run_one_at_a_time(retrieve):
    running, overlaps = [], []

    def slow(*args, **kwargs):
        overlaps.extend(running)
        running.append(1)
        time.sleep(0.05)
        running.pop()
        return {"chunks": [CHUNK], "answerable": True}

    retrieve.side_effect = slow
    with ThreadPoolExecutor() as pool:
        answers = list(pool.map(ask, ["EU", "UK", "CA"]))
    assert all(a["ok"] for a in answers) and not overlaps


@pytest.mark.skipif(not CHROMA_DIR.exists(), reason="no index: run python src/embed.py")
@pytest.mark.parametrize("code, file", [("EU", "eu.pdf"), ("UK", "uk.pdf"), ("CA", "canada.pdf")])
def test_real_index(code, file):
    out = ask(code, "What compensation do I get if my flight is cancelled?")
    assert out["ok"] and out["results"]
    assert {r["file"] for r in out["results"]} == {file}
    assert len(out["sources"]) == len(out["results"])
