"""MCP server (stdio) that exposes the SQL tool of the agent.

Started by the MCP client:  python src/mcp_server.py
stdout carries the MCP protocol: never print to it. Logs go to stderr.
"""
from typing import Any

from mcp.server.fastmcp import FastMCP

from agent.tools.sql import query_flights

mcp = FastMCP("flights", log_level="WARNING")


@mcp.tool()
def sql(question: str) -> dict[str, Any]:
    """Query a small database of FICTIONAL flights (synthetic data, October-November 2026).

    It holds 10 airlines (country, EU or UK carrier, large or small under the Canadian
    rules), 20 airports (city, country, region EU/UK/CA/other) and 200 flights (number,
    route, scheduled and actual arrival in UTC, status on_time/delayed/cancelled/
    denied_boarding, cause of the disruption, distance in km).

    Use it for facts, counts, averages and comparisons about these flights: how late a
    flight was, why it was cancelled, how long a route is, which airline has most delays.

    It cannot answer questions about legal rules or compensation amounts (use the documents)
    or about real or live flights and news (use the web).

    Args:
        question: one complete question in plain English, not SQL. Include every detail
            needed (flight number, date, airline, cities): earlier messages are not visible.

    Returns ok, results (rows), sources (the executed SQL, tables, row_count, truncated),
    error and usage. ok=true with no results means that no flight matches.
    """
    return query_flights(question)


if __name__ == "__main__":
    mcp.run()  # stdio is the default transport
