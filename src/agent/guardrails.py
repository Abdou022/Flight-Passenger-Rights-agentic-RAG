"""Checks around the agent: input guard, reflection on the draft, and citations."""
import re
from typing import Literal

from pydantic import BaseModel

from agent import prompts
from agent.llm import add_usage, is_bad_generation, new_usage
from agent.state import AgentState


class GuardVerdict(BaseModel):
    """Classification of the user's message."""
    verdict: Literal["allowed", "about", "out_of_scope", "injection"]


class Reflection(BaseModel):
    """Result of the check of a draft answer."""
    verdict: Literal["pass", "retry"]
    correction: str


def _ask_structured(llm, schema: type[BaseModel], messages: list) -> tuple:
    """One LLM call that must answer with `schema`.

    Returns (answer, usage); the answer is None if it does not follow the schema.
    Raises if the API fails.
    """
    usage = new_usage()
    checker = llm.with_structured_output(schema, method="json_schema", strict=True,
                                         include_raw=True)
    try:
        reply = checker.invoke(messages)
    except Exception as e:
        if not is_bad_generation(e):
            raise
        add_usage(usage, None)
        return None, usage
    add_usage(usage, reply["raw"])
    return reply["parsed"], usage


def check_question(llm, state: AgentState) -> tuple[str, dict]:
    """Return (verdict, usage). An unreadable verdict lets the question through."""
    answer, usage = _ask_structured(llm, GuardVerdict, prompts.guard_messages(state))
    return (answer.verdict if answer else "unreadable verdict, allowed"), usage


def check_draft(llm, state: AgentState) -> tuple[str | None, dict]:
    """Return (correction, usage): "" if the draft passes, None if the reply is unreadable."""
    answer, usage = _ask_structured(llm, Reflection, prompts.reflect_messages(state))
    if answer is None:
        return None, usage
    if answer.verdict == "pass":
        return "", usage
    return answer.correction.strip() or "some claims are not supported by their source", usage


# gpt-oss writes [D1], [D1, D2], 【D1】 or 【D1†L1-L3】
CITATION = re.compile(r"[ \t]*[\[【]\s*([DSW]\d+\b[^\[\]【】]*)[\]】]")


def clean_citations(text: str, sources: list[dict]) -> tuple[str, list[dict], list[str]]:
    """Rewrite citations as [D1][D2] and remove the ids that do not exist.

    Returns the text, the cited sources in order of first citation, and the removed ids.
    """
    known = {source["id"]: source for source in sources}
    cited, removed = {}, []

    def rewrite(match: re.Match) -> str:
        ids = dict.fromkeys(re.findall(r"\b[DSW]\d+\b", match[1]))
        removed.extend(i for i in ids if i not in known)
        valid = [i for i in ids if i in known]
        cited.update((i, known[i]) for i in valid)
        space = match[0][:len(match[0]) - len(match[0].lstrip())]
        return space + "".join(f"[{i}]" for i in valid) if valid else ""

    return CITATION.sub(rewrite, text).strip(), list(cited.values()), removed


def without_citations(text: str) -> str:
    """For the memory: ids restart at each question, so old ones must not be seen again."""
    return CITATION.sub("", text)
