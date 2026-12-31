"""The LLM used by the agent and by the SQL tool, and the count of its tokens and waits."""
import os
import threading
import time

import groq
import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from agent import config


# shortcut: one counter for the whole process, because LangChain may call the LLM in another
# thread. Two sessions at the same time can attribute a wait to each other; if that matters,
# carry the counter in a contextvar.
_wait_lock = threading.Lock()
_waited_s = 0.0


def take_wait_s() -> float:
    """Return the seconds spent waiting for Groq rate limits since the last call, and reset."""
    global _waited_s
    with _wait_lock:
        waited, _waited_s = _waited_s, 0.0
    return waited


class RateLimitTransport(httpx.BaseTransport):
    """Waits and sends the request again when Groq answers 429, and counts the waiting time.

    The Groq SDK can do this alone, but then the waits are hidden in the latency.
    """

    def __init__(self, inner: httpx.BaseTransport):
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        global _waited_s
        for retries_left in range(config.LLM_MAX_RETRIES, -1, -1):
            response = self._inner.handle_request(request)
            if response.status_code != 429:
                return response
            wait = _retry_after(response)
            if wait is None or wait > config.RATE_LIMIT_MAX_WAIT_S or not retries_left:
                response.headers["x-should-retry"] = "false"  # the SDK must not retry it either
                return response
            response.read()  # frees the connection for the next try
            time.sleep(wait)
            with _wait_lock:
                _waited_s += wait

    def close(self) -> None:
        self._inner.close()


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds that Groq asks to wait, None if it does not say."""
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return wait if wait >= 0 else None


def _http_client() -> httpx.Client:
    """The SDK's own HTTP client (same timeouts and redirects) with our waits."""
    return groq.DefaultHttpxClient(transport=RateLimitTransport(httpx.HTTPTransport()))


def _check_key() -> None:
    load_dotenv(config.ROOT / ".env")  # does not replace variables that are already set
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing: copy .env.example to .env "
                           "and put your Groq key in it.")


def get_groq_client() -> groq.Groq:
    """The raw Groq client for the classic RAG, with the same waits and retries as the agent."""
    _check_key()
    return groq.Groq(timeout=config.LLM_TIMEOUT_S, max_retries=config.LLM_MAX_RETRIES,
                     http_client=_http_client())


def get_llm() -> ChatGroq:
    """Return the Groq chat model set in config.py. The key comes from .env."""
    _check_key()
    return ChatGroq(
        model=config.MODEL,
        temperature=config.TEMPERATURE,
        timeout=config.LLM_TIMEOUT_S,
        max_retries=config.LLM_MAX_RETRIES,
        http_client=_http_client(),
        # The traces show actions: do not even receive the model's hidden reasoning
        model_kwargs={"include_reasoning": False},
    )


def new_usage() -> dict:
    return {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "wait_s": 0}


def add_usage(usage: dict, reply: AIMessage | None) -> None:
    """Add one LLM call to the total: its tokens and its rate-limit wait.

    reply is None when Groq rejected what the model wrote: the tokens are then unknown.
    """
    tokens = (reply and reply.usage_metadata) or {}
    usage["input_tokens"] += tokens.get("input_tokens", 0)
    usage["output_tokens"] += tokens.get("output_tokens", 0)
    usage["llm_calls"] += 1
    usage["wait_s"] += take_wait_s()


def is_bad_generation(error: Exception) -> bool:
    """True if Groq answered 400 because the model wrote an invalid tool call or JSON."""
    return isinstance(error, groq.BadRequestError) and any(
        code in str(error) for code in ("tool_use_failed", "json_validate_failed"))
