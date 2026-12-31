"""The SQL tool with a fake LLM on a temporary copy of the database."""
import hashlib
import sqlite3
import sys
from contextlib import closing

import pytest
from langchain_core.messages import AIMessage

from agent import config
from agent.llm import get_llm
from agent.tools import sql

sys.path.insert(0, str(config.ROOT / "db"))
import seed  # noqa: E402

RUNAWAY = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) AS m FROM r"


class FakeLLM:
    """Gives the prepared replies one by one and remembers what it was asked."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(self.replies.pop(0), usage_metadata={
            "input_tokens": 100, "output_tokens": 10, "total_tokens": 110})


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    path = tmp_path / "with space" / "flights.db"
    path.parent.mkdir()
    seed.build(path)
    monkeypatch.setattr(config, "DB_PATH", path)
    return path


def expected(query: str) -> list[tuple]:
    """Run a query with a normal connection, to compare."""
    with closing(sqlite3.connect(config.DB_PATH)) as conn:
        return conn.execute(query).fetchall()


# --- query_flights ---

def test_join_airports_twice():
    query = """SELECT f.flight_no AS flight_no, o.city AS origin, d.city AS destination
        FROM flights f JOIN airports o ON o.id = f.origin_id
        JOIN airports d ON d.id = f.destination_id WHERE f.id = 1"""
    llm = FakeLLM(query)
    answer = sql.query_flights("Route of the first flight?", llm)
    assert answer == {
        "ok": True,
        "results": [{"flight_no": "AF100", "origin": "Paris", "destination": "Nice"}],
        "sources": [{"type": "sql", "query": query, "tables": ["airports", "flights"],
                     "row_count": 1, "truncated": False}],
        "error": None,
        "usage": {"input_tokens": 100, "output_tokens": 10, "llm_calls": 1, "wait_s": 0},
    }
    prompt, question = llm.calls[0]
    assert "CREATE TABLE flights" in prompt.text
    assert question.text == "Route of the first flight?"


def test_filter_in_a_code_fence():
    answer = sql.query_flights("Airlines small under the Canadian rules?", FakeLLM(
        "```sql\nSELECT name AS name FROM airlines WHERE ca_size = 'small';\n```"))
    assert answer["results"] == [{"name": "Air North"}]
    assert "```" not in answer["sources"][0]["query"]


def test_aggregation():
    query = "SELECT status AS status, COUNT(*) AS n FROM flights GROUP BY status ORDER BY status"
    answer = sql.query_flights("Flights per status?", FakeLLM(query))
    assert [tuple(row.values()) for row in answer["results"]] == expected(query)
    assert sum(row["n"] for row in answer["results"]) == 200


def test_no_rows_is_a_success_with_a_source():
    answer = sql.query_flights("Flight ZZ999?", FakeLLM(
        "SELECT id AS id FROM flights WHERE flight_no = 'ZZ999'"))
    assert answer["ok"] is True
    assert answer["results"] == []
    assert answer["sources"][0]["row_count"] == 0


def test_sql_error_is_corrected_once():
    llm = FakeLLM("SELECT nme FROM airlines", "SELECT COUNT(*) AS n FROM airlines")
    answer = sql.query_flights("How many airlines?", llm)
    assert answer["ok"] is True
    assert answer["results"] == [{"n": 10}]
    assert "no such column: nme" in llm.calls[1][-1].text
    assert answer["usage"] == {"input_tokens": 200, "output_tokens": 20, "llm_calls": 2, "wait_s": 0}


def test_two_sql_errors():
    llm = FakeLLM("SELECT a FROM flights", "SELECT b FROM flights", "SELECT 1 AS n")
    answer = sql.query_flights("?", llm)
    assert answer["ok"] is False
    assert answer["results"] == answer["sources"] == []
    assert answer["error"] == "SQL error: no such column: b"
    assert answer["query"] == "SELECT b FROM flights"
    assert answer["usage"]["llm_calls"] == 2


def test_question_the_schema_cannot_answer():
    answer = sql.query_flights("Price of AF100?", FakeLLM("CANNOT_ANSWER: no ticket prices"))
    assert answer["ok"] is False
    assert answer["error"] == "The flights database cannot answer this: no ticket prices"
    assert "query" not in answer
    assert answer["usage"]["llm_calls"] == 1


def test_write_from_the_llm_is_refused():
    answer = sql.query_flights("Delete all", FakeLLM("DELETE FROM flights", "DROP TABLE flights"))
    assert answer["ok"] is False
    assert expected("SELECT COUNT(*) FROM flights") == [(200,)]


def test_llm_failure_does_not_raise():
    class BrokenLLM:
        def invoke(self, messages):
            raise ConnectionError("network down")

    answer = sql.query_flights("?", BrokenLLM())
    assert answer["ok"] is False
    assert answer["error"] == "ConnectionError: network down"


def test_missing_database(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nothing.db")
    answer = sql.query_flights("?", FakeLLM("SELECT 1 AS n"))
    assert answer["ok"] is False
    assert "python db/seed.py" in answer["error"]
    assert not (tmp_path / "nothing.db").exists()


# --- get_llm ---

def test_blank_key_is_an_error_even_with_a_key_in_the_env_file(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-file")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is missing"):
        get_llm()


def test_get_llm_uses_the_config(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    llm = get_llm()
    assert llm.model_name == config.MODEL
    assert llm.request_timeout == config.LLM_TIMEOUT_S
    assert llm.max_retries == config.LLM_MAX_RETRIES


# --- execute_readonly ---

def test_row_limit():
    result = sql.execute_readonly("SELECT id AS id FROM flights")
    assert len(result["rows"]) == config.SQL_ROW_LIMIT
    assert result["truncated"] is True
    exact = sql.execute_readonly(f"SELECT id AS id FROM flights LIMIT {config.SQL_ROW_LIMIT}")
    assert exact["truncated"] is False


def test_runaway_query_is_stopped(monkeypatch):
    monkeypatch.setattr(config, "SQL_TIMEOUT_S", 0.2)
    with pytest.raises(TimeoutError, match="stopped after 0.2 s"):
        sql.execute_readonly(RUNAWAY)


def test_columns_with_the_same_name_are_refused():
    with pytest.raises(ValueError, match="same name"):
        sql.execute_readonly("SELECT o.city, d.city FROM airports o, airports d")


FORBIDDEN = [
    "INSERT INTO airlines (iata) VALUES ('XX')",
    "UPDATE flights SET status = 'on_time'",
    "DELETE FROM flights",
    "DROP TABLE flights",
    "CREATE TEMP TABLE t (a)",
    "PRAGMA user_version = 5",
    "ATTACH DATABASE 'other.db' AS other",
    "VACUUM INTO 'copy.db'",
    "WITH x AS (SELECT 1) DELETE FROM flights",
    "WITH x AS (SELECT 1) INSERT INTO airlines (iata) SELECT 'XX' FROM x",
    "SELECT * FROM pragma_table_info('flights')",
    "SELECT load_extension('evil')",
]


@pytest.mark.parametrize("query", FORBIDDEN + [
    "SELECT 1 AS n; DROP TABLE flights",
    "SELECT 1 AS n; SELECT 2 AS n",
])
def test_forbidden_queries(db, query):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    with pytest.raises((ValueError, sqlite3.Error)):
        sql.execute_readonly(query)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert [file.name for file in db.parent.iterdir()] == ["flights.db"]


@pytest.mark.parametrize("query", FORBIDDEN)
def test_authorizer_alone_blocks_forbidden_queries(query):
    """Without the SELECT/WITH check, the connection itself still refuses."""
    with closing(sql.connect_readonly(set())) as conn:
        with pytest.raises(sqlite3.Error, match="not authorized|authorization denied"):
            conn.execute(query)


def test_mode_ro_alone_blocks_writes():
    """Without the authorizer either, the file is still opened read-only."""
    with closing(sql.connect_readonly(set())) as conn:
        conn.set_authorizer(None)
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            conn.execute("DELETE FROM flights")
