"""State of the graph. The checkpointer keeps it between the questions of one thread."""
from typing import TypedDict

from langchain_core.messages import BaseMessage, HumanMessage


class AgentState(TypedDict, total=False):
    # Kept from one question to the next: finished turns, as {question, answer}
    turns: list[dict]

    # Per question: all of it is reset by new_question()
    question: str
    messages: list[BaseMessage]  # question, tool calls, tool replies, draft, correction
    observations: list[str]  # what the tools returned, as shown to the LLM
    sources: list[dict]  # every source found, with its id (D1, S1, W1...)
    tool_calls: int
    empty_searches: dict[str, int]  # document searches without result, per jurisdiction
    draft: str
    correction: str  # what reflect asks to fix; empty if nothing
    reflection_retries: int
    trace: list[dict]
    answer: str
    cited_sources: list[dict]
    refused: bool


def new_question(question: str) -> AgentState:
    """Graph input: overwrites every field except `turns`."""
    return {
        "question": question,
        "messages": [HumanMessage(question)],
        "observations": [],
        "sources": [],
        "tool_calls": 0,
        "empty_searches": {},
        "draft": "",
        "correction": "",
        "reflection_retries": 0,
        "trace": [],
        "answer": "",
        "cited_sources": [],
        "refused": False,
    }
