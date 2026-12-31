"""Constants and limits of the agent. No side effects at import time."""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "db" / "flights.db"  # synthetic flights database
TRACE_DIR = ROOT / "traces"  # local JSONL traces (git-ignored)

# LLM
MODEL = "openai/gpt-oss-120b"  # same as generate.MODEL, needed for a fair comparison
TEMPERATURE = 0
LLM_TIMEOUT_S = 60
LLM_MAX_RETRIES = 3  # timeouts, server errors and rate limits
RATE_LIMIT_MAX_WAIT_S = 60  # Groq asks for more when the daily quota is used up: do not wait

# Agent loop, per question
MAX_TOOL_CALLS = 6
MAX_REFORMULATIONS = 2  # new document queries when nothing passes the similarity floor
MAX_REFLECTION_RETRIES = 1  # times reflect can send a draft back
RECURSION_LIMIT = 30  # LangGraph steps, last safety net (the longest legal run needs 19)
MEMORY_TURNS = 3  # recent conversation turns sent to the LLM
MAX_QUESTION_CHARS = 2000

# SQL tool
SQL_ROW_LIMIT = 50
SQL_TIMEOUT_S = 5
SQL_MAX_ATTEMPTS = 2  # first query + one correction
SQL_MAX_VALUE_BYTES = 1_000_000  # longest text one SQL function can build

# MCP server of the SQL tool
MCP_START_TIMEOUT_S = 30
MCP_CALL_TIMEOUT_S = 150  # includes the LLM calls that write the SQL and their rate-limit waits

# Web tool
WEB_MAX_RESULTS = 5
WEB_TIMEOUT_S = 15
WEB_RETRY_WAIT_S = 2  # one retry on timeout or rate limit

# Traces
TRACE_TEXT_CHARS = 300  # longest observation kept in a trace step
LANGFUSE_TIMEOUT_S = 5  # one request, and the final flush
