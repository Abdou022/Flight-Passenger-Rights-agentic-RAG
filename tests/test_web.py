import threading
from datetime import date
from unittest.mock import MagicMock

import pytest
from langchain_tavily.tavily_search import TavilySearchAPIWrapper

from agent import config
from agent.tools import web as module
from agent.tools.web import web

KEY = "tvly-secret"
PAGE = {"title": "Strike", "url": "https://news.example/strike", "content": "Flights cancelled", "score": 0.9}
RATE_LIMIT = ValueError("Error 429: Too many requests")


@pytest.fixture(autouse=True)
def api(monkeypatch):
    """Replace the HTTP call only, so the real TavilySearch code still runs."""
    fake = MagicMock(return_value={"results": [PAGE]})
    monkeypatch.setattr(TavilySearchAPIWrapper, "raw_results", fake)
    monkeypatch.setattr(module, "load_dotenv", lambda path: None)  # ignore the developer's .env
    monkeypatch.setenv("TAVILY_API_KEY", KEY)
    monkeypatch.setattr(config, "WEB_RETRY_WAIT_S", 0)
    return fake


def ask():
    return web.invoke({"query": "airport strike"})


def test_success(api):
    out = ask()
    result = {"title": "Strike", "url": PAGE["url"], "snippet": "Flights cancelled",
              "retrieved_on": date.today().isoformat()}
    assert out == {"ok": True, "results": [result], "sources": [{"type": "web", **result}], "error": None}
    assert api.call_args.kwargs["max_results"] == config.WEB_MAX_RESULTS


def test_no_results(api):
    api.return_value = {"results": []}
    assert ask() == {"ok": True, "results": [], "sources": [], "error": None}


def test_missing_key(api, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    out = ask()
    assert not out["ok"] and "TAVILY_API_KEY" in out["error"]
    api.assert_not_called()


def test_timeout_is_enforced(api, monkeypatch):
    never = threading.Event()
    monkeypatch.setattr(config, "WEB_TIMEOUT_S", 0.2)
    api.side_effect = lambda **kwargs: never.wait(5)
    out = ask()
    never.set()
    assert not out["ok"] and "no answer after 0.2 s" in out["error"]
    assert api.call_count == 2


def test_rate_limit_then_success(api):
    api.side_effect = [RATE_LIMIT, {"results": [PAGE]}]
    assert ask()["ok"]
    assert api.call_count == 2


def test_failure_after_retry(api):
    api.side_effect = RATE_LIMIT
    out = ask()
    assert not out["ok"] and "429" in out["error"]
    assert api.call_count == 2


def test_other_errors_are_not_retried_and_hide_the_key(api):
    api.side_effect = RuntimeError(f"bad header Bearer {KEY}")
    out = ask()
    assert not out["ok"] and "RuntimeError" in out["error"] and KEY not in out["error"]
    assert api.call_count == 1


def test_non_http_url_is_dropped(api):
    api.return_value = {"results": [{**PAGE, "url": "javascript:alert(1)"}, PAGE]}
    out = ask()
    assert [r["url"] for r in out["results"]] == [PAGE["url"]]
    assert len(out["sources"]) == 1


def test_missing_query_does_not_raise():
    assert not web.invoke({})["ok"]
