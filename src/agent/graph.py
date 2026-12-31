"""The agent: input_guard -> agent <-> tools -> reflect -> (one retry) agent -> finalize."""
import time

import groq
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from agent import config, guardrails, prompts, trace
from agent.llm import add_usage, get_llm, is_bad_generation, new_usage, take_wait_s
from agent.mcp_client import SqlMcpClient
from agent.state import AgentState, new_question
from agent.tools.documents import documents
from agent.tools.web import web

# The sql tool is not here: it is only reached through the MCP server.
LOCAL_TOOLS = {"documents": documents, "web": web}
ID_LETTERS = {"document": "D", "sql": "S", "web": "W"}


class FlightAgent:
    """Single agent with up to three tools. Call close() at the end."""

    def __init__(self, tools: tuple[str, ...] = ("documents", "sql", "web"), llm=None):
        self.tools = tuple(tools)
        if not self.tools or not set(self.tools) <= set(prompts.TOOL_NOTES):
            raise ValueError(f"tools must be chosen among {list(prompts.TOOL_NOTES)}")
        self._llm = llm
        self._sql = SqlMcpClient() if "sql" in self.tools else None  # starts the server (~3 s)
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("input_guard", self._input_guard)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._run_tools)
        graph.add_node("reflect", self._reflect)
        graph.add_node("finalize", self._finalize)

        graph.add_edge(START, "input_guard")
        # The guard writes the answer itself when the question must not reach the agent
        graph.add_conditional_edges("input_guard", lambda s: "stop" if s["answer"] else "ok",
                                    {"ok": "agent", "stop": END})
        graph.add_conditional_edges("agent", lambda s: "tool calls" if s["messages"][-1].tool_calls
                                    else "draft", {"tool calls": "tools", "draft": "reflect"})
        graph.add_edge("tools", "agent")
        graph.add_conditional_edges("reflect", lambda s: "retry" if s["correction"] else "pass",
                                    {"retry": "agent", "pass": "finalize"})
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=InMemorySaver())

    # ---- Public methods ----

    def ask(self, question: str, thread_id: str) -> dict:
        """Answer one question. LLM, tool and network failures are reported, never raised.

        Returns {answer, refused, sources, trace, usage, latency_s, error}.
        latency_s is the total time: subtract usage["wait_s"] to leave out the rate limits.
        """
        take_wait_s()  # forget the waits of calls made outside this question
        start = time.perf_counter()
        run_config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": config.RECURSION_LIMIT,
            "run_name": "flight-agent",
            "callbacks": trace.langfuse_callbacks(),
            "metadata": {"langfuse_session_id": thread_id},
        }
        error = None
        try:
            state = self.graph.invoke(new_question(question), run_config)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
            # The steps done before the failure are in the checkpoint
            state = {**self.graph.get_state(run_config).values, "answer": _explain(e),
                     "cited_sources": [], "refused": False}
        steps = state.get("trace", [])
        usage = trace.total_usage(steps)
        # The wait of an LLM call that failed is in no step
        usage["wait_s"] = round(usage["wait_s"] + take_wait_s(), 3)
        result = {
            "answer": state["answer"],
            "refused": state["refused"],
            "sources": state["cited_sources"],
            "trace": steps,
            "usage": usage,
            "latency_s": round(time.perf_counter() - start, 3),
            "error": error,
        }
        trace.save(thread_id, question, result)
        return result

    def close(self) -> None:
        """Stop the MCP server and send the last Langfuse data."""
        if self._sql:
            self._sql.close()
        trace.flush_langfuse()

    # ---- Nodes: each one returns the state fields it changes ----

    def _input_guard(self, state: AgentState) -> dict:
        start = time.perf_counter()
        question, usage = state["question"], None
        answer, refused = "", True
        if not question.strip():
            verdict, answer = "empty question", prompts.EMPTY_QUESTION
        elif len(question) > config.MAX_QUESTION_CHARS:
            verdict, answer = "question too long", prompts.TOO_LONG
        else:
            verdict, usage = guardrails.check_question(self._get_llm(), state)
            refused = verdict != "about"
            answer = {"about": prompts.ABOUT, "out_of_scope": prompts.OUT_OF_SCOPE,
                      "injection": prompts.INJECTION}.get(verdict, "")
        step = trace.step("input_guard", time.perf_counter() - start, verdict, usage=usage)
        return {"answer": answer, "refused": bool(answer) and refused,
                "trace": state["trace"] + [step]}

    def _agent(self, state: AgentState) -> dict:
        """Call the LLM: it either asks for tools or writes a draft answer."""
        start = time.perf_counter()
        usage = new_usage()
        note = ""
        reply = None
        if state["tool_calls"] < config.MAX_TOOL_CALLS:
            reply = self._choose_action(state, usage)
            if reply is None and not state["observations"]:
                raise RuntimeError("the model gave no usable reply")
        if reply is None:
            limit = state["tool_calls"] >= config.MAX_TOOL_CALLS
            note = ("tool call limit reached" if limit else "no usable reply") + ", final answer: "
            reply = self._get_llm().invoke(prompts.final_messages(state, self.tools))
            add_usage(usage, reply)
            if not reply.text.strip():
                raise RuntimeError("the model gave an empty answer")
            reply = AIMessage(reply.text)

        if reply.tool_calls:
            action = "calls " + ", ".join(call["name"] for call in reply.tool_calls)
        else:
            action = "draft: " + reply.text
        step = trace.step("agent", time.perf_counter() - start, note + action, usage=usage)
        # A retry may search again first: the draft to correct is kept until the new one
        return {"messages": state["messages"] + [reply], "trace": state["trace"] + [step],
                "draft": state["draft"] if reply.tool_calls else reply.text}

    def _choose_action(self, state: AgentState, usage: dict) -> AIMessage | None:
        """Call the LLM with its tools. None if it twice gives an empty or invalid reply."""
        tools = [self._sql.tool if name == "sql" else LOCAL_TOOLS[name] for name in self.tools]
        llm = self._get_llm().bind_tools(tools)
        for _ in range(2):
            try:
                reply = llm.invoke(prompts.agent_messages(state, self.tools))
            except groq.BadRequestError as e:
                if not is_bad_generation(e):
                    raise
                add_usage(usage, None)
                continue
            add_usage(usage, reply)
            if reply.tool_calls or reply.text.strip():
                # Copy only what we need: no malformed tool call, no hidden reasoning
                return AIMessage(reply.text, tool_calls=reply.tool_calls)
        return None

    def _run_tools(self, state: AgentState) -> dict:
        """Run the tool calls of the last message, within the limits, and number the sources."""
        calls = state["messages"][-1].tool_calls
        left = config.MAX_TOOL_CALLS - state["tool_calls"]
        empty_searches = dict(state["empty_searches"])
        sources, messages, observations, steps = list(state["sources"]), [], [], []

        with ContextThreadPoolExecutor() as pool:
            # sql and web run in parallel. Document searches run one by one: each may be the
            # last one allowed for its jurisdiction.
            jobs = [pool.submit(self._run_tool, call)
                    if i < left and call["name"] != "documents" else None
                    for i, call in enumerate(calls)]
            for i, call in enumerate(calls):
                if i >= left:
                    result, latency = _not_run("Tool call limit reached: this call was not run."), 0
                elif jobs[i]:
                    result, latency = jobs[i].result()
                else:
                    result, latency = self._search_documents(call, empty_searches)

                ids = _number_sources(sources, result["sources"])
                text = prompts.as_untrusted(call["name"], _view_for_llm(call["name"], result, ids))
                observations.append(text)
                messages.append(ToolMessage(text, tool_call_id=call["id"], name=call["name"]))
                steps.append(trace.step("tools", latency, _summary(result), tool=call["name"],
                                        input=call["args"], source_ids=list(dict.fromkeys(ids)),
                                        usage=result.get("usage")))
        return {
            "messages": state["messages"] + messages,
            "observations": state["observations"] + observations,
            "sources": sources,
            "tool_calls": state["tool_calls"] + len(calls),
            "empty_searches": empty_searches,
            "trace": state["trace"] + steps,
        }

    def _run_tool(self, call: dict) -> tuple[dict, float]:
        """Run one call. Returns (result in the common tool format, seconds)."""
        start = time.perf_counter()
        name = call["name"]
        try:
            if name not in self.tools:
                result = _not_run(f"Unknown tool. Available: {', '.join(self.tools)}.")
            elif name == "sql":
                result = self._sql.call(call)
            else:
                result = LOCAL_TOOLS[name].invoke(call["args"])
        except Exception as e:  # the tools do not raise, this is a last net
            result = _not_run(f"The tool failed ({type(e).__name__}).")
        return result, time.perf_counter() - start

    def _search_documents(self, call: dict, empty_searches: dict) -> tuple[dict, float]:
        """Run a documents call, unless too many searches found nothing in this jurisdiction."""
        place = str(call["args"].get("jurisdiction"))
        allowed = 1 + config.MAX_REFORMULATIONS
        if empty_searches.get(place, 0) >= allowed:
            return _not_run(f"{place} is closed for this question: {allowed} searches found "
                            "nothing. Say that the documents do not answer this point."), 0
        result, latency = self._run_tool(call)
        if result["ok"] and not result["results"]:
            empty_searches[place] = empty_searches.get(place, 0) + 1
            left = allowed - empty_searches[place]
            result = {**result, "note": f"No relevant passage. New searches left for {place}: {left}."}
        return result, latency

    def _reflect(self, state: AgentState) -> dict:
        """Check the draft once. A draft already corrected goes straight to finalize."""
        start = time.perf_counter()
        correction, usage = "", None
        if state["reflection_retries"] >= config.MAX_REFLECTION_RETRIES:
            note = "not checked again: the retry is already used"
        else:
            try:
                correction, usage = guardrails.check_draft(self._get_llm(), state)
                note = {"": "pass", None: "unreadable check, draft kept"}.get(
                    correction, f"retry: {correction}")
            except Exception as e:
                note = f"check failed ({type(e).__name__}), draft kept"
        step = trace.step("reflect", time.perf_counter() - start, note, usage=usage)
        update = {"correction": correction or "", "trace": state["trace"] + [step]}
        if correction:
            update["reflection_retries"] = state["reflection_retries"] + 1
            update["messages"] = state["messages"] + [prompts.correction_message(correction)]
        return update

    def _finalize(self, state: AgentState) -> dict:
        """Check the citations, add the disclaimer, remember the turn. No LLM."""
        start = time.perf_counter()
        text, cited, removed = guardrails.clean_citations(state["draft"], state["sources"])
        is_clarification = not cited and "?" in text
        answer = text if is_clarification else f"{text}\n\n{prompts.DISCLAIMER}"
        if any(source["type"] == "sql" for source in state["sources"]):
            answer += f"\n\n{prompts.FICTIONAL}"
        turns = state.get("turns", []) + [
            {"question": state["question"], "answer": guardrails.without_citations(text)}]
        note = f"{len(cited)} cited sources"
        if removed:
            note += f", unknown ids removed: {', '.join(removed)}"
        step = trace.step("finalize", time.perf_counter() - start, note,
                          source_ids=[source["id"] for source in cited])
        return {"answer": answer, "cited_sources": cited, "turns": turns[-config.MEMORY_TURNS:],
                "trace": state["trace"] + [step]}

    def _get_llm(self):
        """Created at the first use, so that a missing key is reported by ask()."""
        if self._llm is None:
            self._llm = get_llm()
        return self._llm


# ---- Helpers ----

def _not_run(reason: str) -> dict:
    return {"ok": False, "results": [], "sources": [], "error": reason}


def _number_sources(known: list[dict], found: list[dict]) -> list[str]:
    """Return the id (D1, S1, W1...) of each found source, adding the new ones to `known`."""
    def identity(source):
        return source.get("chunk_id") or source.get("url") or source["query"]

    ids = []
    for source in found:
        source = dict(source)
        if source["type"] == "document":  # "id" becomes the label shown in the answer
            source["chunk_id"] = source.pop("id")
        same = [s for s in known if s["type"] == source["type"] and identity(s) == identity(source)]
        if same:
            source = same[0]
        else:
            number = 1 + sum(s["type"] == source["type"] for s in known)
            source["id"] = f"{ID_LETTERS[source['type']]}{number}"
            known.append(source)
        ids.append(source["id"])
    return ids


def _view_for_llm(tool: str, result: dict, ids: list[str]) -> dict:
    """The part of a tool result that the LLM needs, with the ids to cite."""
    if not result["ok"]:
        return {"error": result["error"]}
    if tool == "sql":
        source = result["sources"][0]
        return {"id": ids[0], "query": source["query"], "truncated": source["truncated"],
                "rows": result["results"]}
    # A passage starts with its jurisdiction, file and heading: no need to repeat them
    fields = ("text",) if tool == "documents" else ("title", "url", "snippet")
    view = {"results": [{"id": i, **{f: r[f] for f in fields}}
                        for i, r in zip(ids, result["results"])]}
    if "note" in result:
        view["note"] = result["note"]
    return view


def _summary(result: dict) -> str:
    """Short text for the trace."""
    text = f"{len(result['results'])} results" if result["ok"] else f"error: {result['error']}"
    query = result.get("query") or next((s["query"] for s in result["sources"] if "query" in s), None)
    return " | ".join(filter(None, [text, result.get("note"), query and f"SQL: {query}"]))


def _explain(error: Exception) -> str:
    """Plain-language message for a question that failed."""
    if isinstance(error, groq.RateLimitError):
        return "The language model's rate limit is reached. Please wait a minute and try again."
    if getattr(error, "status_code", None) == 413:  # one request above the tokens-per-minute limit
        return "This question needs more text than the language model's plan accepts. Try a simpler question."
    if isinstance(error, groq.AuthenticationError):
        return "The language model refused the API key. Check GROQ_API_KEY in the .env file."
    if isinstance(error, groq.APIConnectionError):  # includes timeouts
        return "The language model cannot be reached. Check the network and try again."
    if isinstance(error, GraphRecursionError):
        return "I could not finish this question within the step limit. Try a simpler question."
    if isinstance(error, RuntimeError) and "GROQ_API_KEY" in str(error):
        return str(error)
    return "Something went wrong while answering. Please try again."
