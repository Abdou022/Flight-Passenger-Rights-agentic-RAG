"""Client side of MCP: keeps src/mcp_server.py running and calls its `sql` tool.

Starting the server takes about 3 s, so one session stays open as long as the agent.
The MCP library is async only: the session lives in the event loop of a background thread.
"""
import asyncio
import logging
import os
import sys
import threading

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from agent import config

logger = logging.getLogger(__name__)
SERVER_ARGS = [str(config.ROOT / "src" / "mcp_server.py")]

# Shown to the LLM only if the server could not start: calling it tries again.
UNKNOWN_TOOL = {"type": "function", "function": {
    "name": "sql",
    "description": "Query a small database of FICTIONAL flights (currently hard to reach).",
    "parameters": {"type": "object", "required": ["question"],
                   "properties": {"question": {"type": "string"}}}}}


class _Session:
    """One running server with its open MCP session."""

    async def open(self) -> "_Session":
        self._stop = asyncio.Event()
        ready = asyncio.get_running_loop().create_future()
        self._owner = asyncio.create_task(self._own(ready))
        try:
            self.tool = await asyncio.wait_for(ready, config.MCP_START_TIMEOUT_S)
        except TimeoutError:
            self._owner.cancel()
            raise
        return self

    async def _own(self, ready: asyncio.Future) -> None:
        """Enter and leave the session in this single task, as anyio requires."""
        # The server does not inherit our variables: pass the key if there is one here.
        env = {name: os.environ[name] for name in ["GROQ_API_KEY"] if name in os.environ}
        client = MultiServerMCPClient({"flights": {
            "transport": "stdio", "command": sys.executable, "args": SERVER_ARGS, "env": env}})
        try:
            async with client.session("flights") as session:
                [tool] = await load_mcp_tools(session)
                ready.set_result(tool)
                await self._stop.wait()
        except Exception as e:  # the server could not start, or died
            if not ready.done():
                ready.set_exception(e)

    async def call(self, tool_call: dict):
        """Return the ToolMessage. Raises if the server dies or is too slow."""
        call = asyncio.ensure_future(self.tool.ainvoke(tool_call))
        await asyncio.wait({call, self._owner}, timeout=config.MCP_CALL_TIMEOUT_S,
                           return_when=asyncio.FIRST_COMPLETED)
        if call.done():
            return call.result()
        call.cancel()
        if self._owner.done():
            raise ConnectionError("the MCP server stopped")
        raise TimeoutError(f"no answer after {config.MCP_CALL_TIMEOUT_S} s")

    async def close(self) -> None:
        self._stop.set()
        await asyncio.wait({self._owner}, timeout=10)


class SqlMcpClient:
    """The `sql` tool of the MCP server, usable from normal (sync) code."""

    def __init__(self):
        self.tool = UNKNOWN_TOOL  # what the LLM sees; replaced by the server's own description
        self._session = None
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            self._open()
        except Exception as e:  # the agent still works with its other tools
            logger.warning("The MCP server did not start: %s: %s", type(e).__name__, e)

    def call(self, tool_call: dict) -> dict:
        """Run one tool call of the LLM. Never raises; reopens a dead server once."""
        for last_try in (False, True):
            session = None
            try:
                session = self._open()
                return _read(self._run(session.call(tool_call)))
            except Exception as e:
                if session:
                    self._drop(session)  # dead or stuck: the next call starts a new one
                if last_try or isinstance(e, TimeoutError):
                    return _failure(f"The flights database is unavailable "
                                    f"({type(e).__name__}: {e})")

    def close(self) -> None:
        """Stop the server and the background thread."""
        if self._loop.is_closed():
            return
        if self._session:
            self._drop(self._session)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)
        if not self._thread.is_alive():
            self._loop.close()

    def _run(self, coroutine):
        """Run a coroutine in the background loop and wait for its result."""
        longest = config.MCP_START_TIMEOUT_S + config.MCP_CALL_TIMEOUT_S
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(longest)

    def _open(self) -> _Session:
        """Return the open session, or start one."""
        with self._lock:
            if self._loop.is_closed():
                raise RuntimeError("the agent is closed")
            if self._session is None:
                self._session = self._run(_Session().open())
                self.tool = self._session.tool
            return self._session

    def _drop(self, session: _Session) -> None:
        with self._lock:
            if self._session is not session:
                return  # another thread already did it
            self._session = None
            try:
                self._run(session.close())
            except Exception as e:
                logger.warning("The MCP server did not stop cleanly: %s", e)


def _read(message) -> dict:
    """The dict returned by the tool, or a failure if the server reported an MCP error."""
    if message.artifact:
        return message.artifact["structured_content"]
    return _failure(f"The flights database refused the call: {message.text}")


def _failure(error: str) -> dict:
    return {"ok": False, "results": [], "sources": [], "error": error[:300]}
