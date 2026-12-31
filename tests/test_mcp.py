"""The SQL tool through a real MCP server process (stdio) and langchain-mcp-adapters."""
import json
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from agent import config

sys.path.insert(0, str(config.ROOT / "db"))
import seed  # noqa: E402

# Same server, but the LLM is fake and the database is the file given as argument
FAKE_LLM_SERVER = """
import sys
from pathlib import Path
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
import mcp_server
from agent import config
from agent.tools import sql

config.DB_PATH = Path(sys.argv[1])
reply = AIMessage("SELECT city AS city, iata AS iata FROM airports WHERE iata = 'YUL'")
sql.get_llm = lambda: GenericFakeChatModel(messages=iter([reply]))
mcp_server.mcp.run()
"""


async def load_sql_tool(args: list[str]):
    """Start the server with these Python arguments and return its only tool."""
    client = MultiServerMCPClient({"flights": {
        "transport": "stdio",
        "command": sys.executable,
        "args": args,
        # A blank key stays blank: load_dotenv does not replace it with the one in .env
        "env": {"GROQ_API_KEY": "", "PYTHONPATH": str(config.ROOT / "src")},
    }})
    [tool] = await client.get_tools()
    return tool


async def call(tool, question: str):
    """Call the tool as the agent does, and return the ToolMessage."""
    return await tool.ainvoke(
        {"type": "tool_call", "id": "1", "name": "sql", "args": {"question": question}})


async def test_without_an_api_key():
    tool = await load_sql_tool([str(config.ROOT / "src" / "mcp_server.py")])
    assert tool.name == "sql"
    assert "FICTIONAL" in tool.description
    assert "legal rules" in tool.description
    assert list(tool.args) == ["question"]

    message = await call(tool, "How many flights?")
    answer = message.artifact["structured_content"]
    assert answer["ok"] is False
    assert "GROQ_API_KEY is missing" in answer["error"]
    assert answer["results"] == answer["sources"] == []
    assert answer["usage"]["llm_calls"] == 0


async def test_rows_come_back_through_mcp(tmp_path):
    seed.build(tmp_path / "flights.db")
    tool = await load_sql_tool(["-c", FAKE_LLM_SERVER, str(tmp_path / "flights.db")])
    message = await call(tool, "Which city is YUL?")

    answer = message.artifact["structured_content"]
    assert answer["ok"] is True
    assert answer["results"] == [{"city": "Montreal", "iata": "YUL"}]
    assert answer["sources"][0]["tables"] == ["airports"]
    # The same answer is in the content, as JSON text: this is what the LLM reads
    [block] = message.content
    assert block["type"] == "text"
    assert json.loads(block["text"]) == answer
