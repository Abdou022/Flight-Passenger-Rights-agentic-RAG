"""The classic RAG, unchanged, with the figures needed to compare it with the agent."""
import time
from types import SimpleNamespace

import generate
from agent import trace
from agent.llm import new_usage, take_wait_s


class _MeteredClient:
    """Looks like a Groq client for generate.answer(), and counts the tokens of each call."""

    def __init__(self, llm, usage: dict, session_id: str | None, parent):
        self._llm, self._usage, self._session_id, self._parent = llm, usage, session_id, parent
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        llm = self._llm or generate.client()  # created only if the LLM is needed
        generation = self._parent and trace.start_observation(
            "Groq", self._session_id, self._parent, as_type="generation",
            model=params["model"], input=params["messages"])
        response = llm.chat.completions.create(**params)
        tokens = response.usage
        self._usage["llm_calls"] += 1
        if tokens:
            self._usage["input_tokens"] += tokens.prompt_tokens
            self._usage["output_tokens"] += tokens.completion_tokens
        trace.end_observation(
            generation, output=response.choices[0].message.content,
            usage_details={"input": self._usage["input_tokens"],
                           "output": self._usage["output_tokens"]})
        return response


def ask_classic(question: str, jurisdictions: list[str] | None = None,
                history: list[dict] | None = None, llm=None,
                session_id: str | None = None) -> dict:
    """Call generate.answer() and return its dict plus `usage` and `latency_s`.

    llm: a groq.Groq client. Pass agent.llm.get_groq_client() to measure the rate-limit waits:
    with the default client of generate.py they stay hidden in the latency.
    The errors of generate.answer() are not caught. At the end of a program, call
    trace.flush_langfuse() to send the last traces.
    """
    usage = new_usage()
    parent = trace.start_observation("classic-rag", session_id, input=question)
    take_wait_s()  # forget the waits of calls made outside this question
    start = time.perf_counter()
    try:
        result = generate.answer(question, jurisdictions=jurisdictions, history=history,
                                 llm=_MeteredClient(llm, usage, session_id, parent))
    except BaseException as e:  # SystemExit too: generate.py raises it when the key is missing
        trace.end_observation(parent, level="ERROR", status_message=type(e).__name__)
        raise
    latency = round(time.perf_counter() - start, 3)
    usage["wait_s"] = round(take_wait_s(), 3)
    trace.end_observation(parent, output=result["answer"])
    return {**result, "usage": usage, "latency_s": latency}
