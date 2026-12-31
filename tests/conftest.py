"""Shared by the agent tests: no real key, traces in a temporary folder, fake tools."""
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import tool

from agent import config, graph


@pytest.fixture
def no_keys(monkeypatch, tmp_path):
    """Blank keys stay blank: load_dotenv does not replace them with those of .env."""
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(config, "TRACE_DIR", tmp_path / "traces")


def passage(chunk_id="eu-1", text="EU rule: 250 euros", jurisdiction="EU"):
    result = {"text": text, "file": "eu.pdf", "pages": "p.3", "heading_path": "Article 7", "score": 0.8}
    return result, {"type": "document", "id": chunk_id, "url": "https://example.org/eu.pdf",
                    "jurisdiction": jurisdiction, **result}


def found(*pairs):
    return {"ok": True, "results": [r for r, _ in pairs], "sources": [s for _, s in pairs], "error": None}


EMPTY = {"ok": True, "results": [], "sources": [], "error": None}
ROWS = {"ok": True, "results": [{"delay": 240}], "error": None,
        "sources": [{"type": "sql", "query": "SELECT 1", "tables": ["flights"], "row_count": 1,
                     "truncated": False}],
        "usage": {"input_tokens": 500, "output_tokens": 50, "llm_calls": 2, "wait_s": 0}}
PAGE = {"title": "Strike", "url": "https://news.test/a", "snippet": "Strike today", "retrieved_on": "2026-12-30"}
NEWS = {"ok": True, "results": [PAGE], "sources": [{"type": "web", **PAGE}], "error": None}


@pytest.fixture
def tools(monkeypatch, no_keys):
    """Replace the three tools. tools.documents / .sql / .web are mocks to configure."""
    fake = MagicMock()
    fake.documents.return_value = found(passage())
    fake.sql.return_value = ROWS
    fake.web.return_value = NEWS

    @tool
    def documents(query: str, jurisdiction: str) -> dict:
        """Search the rules."""
        return fake.documents(query, jurisdiction)

    @tool
    def web(query: str) -> dict:
        """Search the web."""
        return fake.web(query)

    @tool
    def sql(question: str) -> dict:
        """Query the flights."""

    client = MagicMock(tool=sql)
    client.call.side_effect = lambda call: fake.sql(call["args"]["question"])
    monkeypatch.setattr(graph, "SqlMcpClient", lambda: client)
    monkeypatch.setattr(graph, "LOCAL_TOOLS", {"documents": documents, "web": web})
    return fake
