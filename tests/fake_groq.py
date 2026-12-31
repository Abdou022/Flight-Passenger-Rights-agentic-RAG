"""A scripted Groq client behind the real ChatGroq class: no network, no key.

The real langchain-groq code builds the requests, so the tests see exactly what Groq would.
"""
import json

import groq
import httpx
from langchain_groq import ChatGroq

from agent import config

PASS = {"verdict": "pass", "correction": ""}
ALLOWED = {"verdict": "allowed"}


def api_error(cls, status, message="failed"):
    response = httpx.Response(status, request=httpx.Request("POST", "https://groq.test"))
    return cls(message, response=response, body=None)


def tool_call(name, **args):
    return (name, args)


class FakeGroq:
    """Plays a script, one item per LLM call.

    str = text reply, dict = JSON verdict, list = tool calls, Exception = raised.
    Every reply costs 10 input tokens and 1 output token.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def create(self, messages, **params):
        self.requests.append({"messages": messages, **params})
        check_history(messages, params)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        message = {"role": "assistant", "content": "", "reasoning": "SECRET REASONING"}
        if isinstance(item, list):
            n = len(self.requests)
            message["tool_calls"] = [
                {"id": f"call_{n}_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(item)]
        else:
            message["content"] = item if isinstance(item, str) else json.dumps(item)
        return {"choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}}

    def llm(self):
        return ChatGroq(model=config.MODEL, temperature=0, api_key="test", client=self)

    def prompt(self, index):
        """All the text sent in one request."""
        return "\n".join(str(m["content"]) for m in self.requests[index]["messages"])


def check_history(messages, params):
    """Refuse what Groq refuses: tool calls without replies, or a tool history without tools."""
    waiting = set()
    for message in messages:
        if message["role"] == "tool":
            waiting.remove(message["tool_call_id"])
        else:
            assert not waiting, f"tool calls without replies: {waiting}"
        waiting |= {call["id"] for call in message.get("tool_calls") or []}
    assert not waiting
    if any(m["role"] == "tool" for m in messages):
        assert params.get("tools"), "tool messages in a request without tools"
