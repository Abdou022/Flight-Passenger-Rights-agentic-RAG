"""Streamlit interface for the Flight Passenger Rights Assistant.

Usage (from the project root):  streamlit run src/app.py
"""
import json
import re
import uuid
from urllib.parse import quote

import pandas as pd
import streamlit as st

import generate
from agent.classic import ask_classic
from retrieve import THRESHOLD

st.set_page_config(page_title="Flight Passenger Rights Assistant", page_icon="✈️", layout="wide")

EXAMPLES = [
    "How much compensation if my 3,000 km flight is cancelled in the EU?",
    "What do large airlines owe me in Canada if my flight is cancelled?",
    "Am I entitled to compensation if my flight is delayed 4 hours in the UK?",
    "What is denied boarding and what am I entitled to?",
]
AGENT_EXAMPLES = [  # rules, database, web, and a flight that combines them
    "How much compensation for a 3,000 km flight cancelled in the EU?",
    "Which airline has the most delays in the database?",
    "Are there airport strikes in Europe this week?",
    "What am I owed for flight AF100 of 19 November 2026?",
]


@st.cache_resource(show_spinner="Loading the embedding model and the Groq client...")
def load_resources():
    """Load the embedding model and the LLM client once, not on every interaction."""
    from embed import get_model
    get_model()
    return generate.client()


@st.cache_resource(show_spinner="Starting the agent and its flight database...",
                   on_release=lambda agent: agent.close())
def load_agent():
    """Start one agent for the whole app. The conversations are kept apart by their thread_id."""
    from agent.graph import FlightAgent
    from embed import get_model
    get_model()
    return FlightAgent()


def safe(text):
    """Streamlit renders paired $ signs as math: escape them (Canadian amounts are in $)."""
    return text.replace("$", "\\$")


def safe_agent(text):
    """The agent reads web pages: its answer must not make the browser load a remote image."""
    return safe(text).replace("![", "!\\[")


def plain(text):
    """Untrusted title: one line, with the Markdown characters escaped."""
    return re.sub(r"([\\`*_\[\]<>#$:~|!&])", r"\\\1", " ".join(text.split()))


def link(label, url):
    """Markdown link to a web address, or only the label for any other kind of URL."""
    if not url.lower().startswith(("http://", "https://")):
        return label
    return f"[{label}]({quote(url, safe=':/?#@!&*+,;=%~')})"  # parentheses would end the link


def pages(meta):
    if meta["page_start"] == meta["page_end"]:
        return f"p.{meta['page_start']}"
    return f"pp.{meta['page_start']}-{meta['page_end']}"


def show_usage(result):
    """One line with the time and the tokens, to compare the two modes."""
    usage = result["usage"]
    calls = usage["llm_calls"]
    line = (f"{result['latency_s'] - usage['wait_s']:.1f} s · {calls} LLM call{'' if calls == 1 else 's'} · "
            f"{usage['input_tokens']:,} tokens in · {usage['output_tokens']:,} out")
    if usage["wait_s"]:
        line += f" · waited {usage['wait_s']:.1f} s for the rate limit"
    st.caption(line)


def show_classic_result(turn, diagnostic):
    """Render one answered question: answer, sources and, if enabled, the retrieved chunks."""
    result = turn["result"]
    if result["refused"]:
        st.warning(safe(result["answer"]), icon="⚠️")
    else:
        st.markdown(safe(result["answer"]))
    show_usage(result)

    if result["sources"]:
        st.markdown("**Sources**")
        for s in result["sources"]:
            m = s["metadata"]
            st.markdown(
                f"[{s['number']}] **{m['jurisdiction']}** · {m['source_file']} · {pages(m)} · "
                f"{safe(m['heading_path'])} · [original document]({m['source_url']})")
            with st.expander(f"Passage [{s['number']}]"):
                st.text(s["text"])

    if diagnostic:
        with st.expander("Diagnostic: retrieved chunks", expanded=True):
            retrieved = result["retrieved"]
            if result.get("about"):
                st.caption("No retrieval: this question is about the assistant itself, "
                           "so the app answered from its fixed description.")
                return
            used = result["jurisdictions"]
            best = retrieved[0]["similarity"] if retrieved else 0.0
            st.caption(
                f"Jurisdictions searched: {', '.join(used) if used else 'all'} · "
                f"best similarity {best:.3f} · threshold {THRESHOLD:.2f} · "
                f"{'above' if best >= THRESHOLD else 'below'} threshold"
                + (" (the LLM was not called)" if best < THRESHOLD else ""))
            cited = {s["id"] for s in result["sources"]}
            st.dataframe(pd.DataFrame([{
                "rank": i, "similarity": round(c["similarity"], 3),
                "jurisdiction": c["metadata"]["jurisdiction"], "pages": pages(c["metadata"]),
                "section": c["metadata"]["heading_path"], "cited": c["id"] in cited, "chunk": c["id"],
            } for i, c in enumerate(retrieved, start=1)]), hide_index=True, width="stretch")
            for i, c in enumerate(retrieved, start=1):
                with st.expander(f"Chunk {i}: {c['id']} (similarity {c['similarity']:.3f})"):
                    st.text(c["text"])


def show_agent_source(source):
    """One line per source, then what the agent read in it."""
    label = f"[{source['id']}]"
    if source["type"] == "document":
        original = link("original document", source["url"])
        st.markdown(f"{label} **{plain(source['jurisdiction'])}** · {plain(source['file'])} · "
                    f"{source['pages']} · {plain(source['heading_path'])} · {original}")
        with st.expander(f"Passage {label}"):
            st.text(source["text"])
    elif source["type"] == "sql":
        rows = source["row_count"]
        st.markdown(f"{label} Flight database (fictional flights) · {rows} row{'' if rows == 1 else 's'} · "
                    f"{plain(', '.join(source['tables']))}")
        with st.expander(f"Query {label}"):
            st.code(source["query"], language="sql")
    else:
        st.markdown(f"{label} {link(plain(source['title']), source['url'])} · "
                    f"read on {source['retrieved_on']}")
        with st.expander(f"Snippet {label}"):
            st.text(source["snippet"])


def show_trace(steps, diagnostic):
    """The actions of the agent, one row per step."""
    with st.expander(f"Trace: {len(steps)} steps", expanded=diagnostic):
        st.dataframe(pd.DataFrame([{
            "step": n, "node": s["node"], "tool": s["tool"] or "",
            "input": json.dumps(s["input"], ensure_ascii=False) if s["input"] else "",
            "observation": s["observation"], "sources": ", ".join(s["source_ids"]),
            "tokens in": s["input_tokens"], "tokens out": s["output_tokens"],
            "latency (s)": s["latency_s"],
        } for n, s in enumerate(steps, start=1)]), hide_index=True, width="stretch")


def show_agent_result(turn, diagnostic):
    """Render one question answered by the agent: answer, sources and trace."""
    result = turn["result"]
    text = safe_agent(result["answer"])
    if result["error"]:
        st.error(text)
    elif result["refused"]:
        st.warning(text, icon="⚠️")
    else:
        st.markdown(text)
    show_usage(result)

    if result["sources"]:
        st.markdown("**Sources**")
        for source in result["sources"]:
            show_agent_source(source)
    show_trace(result["trace"], diagnostic)


def run_classic(question):
    """Answer with the classic RAG. Returns None if it failed (the error is on the page)."""
    try:
        llm = load_resources()
        messages = [
            {"role": role, "content": text}
            for t in st.session_state.history[-3:]
            for role, text in (("user", t["question"]), ("assistant", t["result"]["answer"]))]
        with st.spinner("Searching the documents..."):
            return ask_classic(question, jurisdictions=chosen, history=messages, llm=llm,
                               session_id=st.session_state.session_id)
    except (Exception, SystemExit) as error:  # missing key (SystemExit), network error, rate limit...
        st.error(f"Something went wrong: {error}")


def run_agent(question):
    """Answer with the agent. Returns None if it could not start (the error is on the page)."""
    try:
        agent = load_agent()
    except Exception as error:
        st.error(f"The agent could not start: {error}")
        return None
    with st.spinner("The agent is choosing its sources (this can take a minute)..."):
        return agent.ask(question, st.session_state.thread_id)  # reports its errors, never raises


# ---------------------------------------------------------------- session
if "history" not in st.session_state:
    st.session_state.history = []        # classic mode
    st.session_state.agent_history = []  # agentic mode
    st.session_state.session_id = str(uuid.uuid4())  # groups the classic traces in Langfuse
    st.session_state.thread_id = str(uuid.uuid4())   # the memory of the agent

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    agentic = st.radio("Mode", ["Classic RAG", "Agentic RAG"], horizontal=True) == "Agentic RAG"
    if not agentic:  # the agent chooses the jurisdictions itself
        chosen = st.multiselect(
            "Jurisdiction", ["EU", "Canada", "UK"],
            help="Leave empty to detect it from the question (e.g. 'in the EU'), or to search all documents.")
    diagnostic = st.toggle("Diagnostic mode", key="diagnostic", help=(  # the key keeps it on across modes
        "Open the trace of each answer." if agentic
        else "Show the retrieved chunks and their similarity scores."))
    history_key = "agent_history" if agentic else "history"
    if st.button("Clear history", width="stretch"):
        st.session_state[history_key] = []
        if agentic:
            st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.header("Try an example")
    for example in AGENT_EXAMPLES if agentic else EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example

    st.header("About")
    st.caption(
        "The agent chooses and combines three sources: the documents (EU Regulation 261/2004, "
        "Canadian Transportation Agency guide, UK guide based on GOV.UK), a database of fictional "
        "flights, and web search. Web pages are not verified. This is information, not legal advice."
        if agentic else
        "Answers come only from three documents: EU Regulation 261/2004 (text), the Canadian "
        "Transportation Agency guide (revised Sept. 2022) and the UK guide based on GOV.UK "
        "(updated Jan. 2024). The EU file does not include court rulings. This is information, "
        "not legal advice.")

# ---------------------------------------------------------------- main page
st.title("✈️ Flight Passenger Rights Assistant")
st.caption(
    "Ask about passenger rights in the EU, Canada and the UK, the flights of the database, or current air travel news."
    if agentic else
    "Ask about delays, cancellations, denied boarding, refunds and compensation in the EU, Canada and the UK.")

run, show_result = (run_agent, show_agent_result) if agentic else (run_classic, show_classic_result)
history = st.session_state[history_key]

for turn in history:
    with st.chat_message("user"):
        st.markdown(safe(turn["question"]))
    with st.chat_message("assistant"):
        show_result(turn, diagnostic)

question = st.chat_input("Ask a question about flight passenger rights") or st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(safe(question))
    with st.chat_message("assistant"):
        result = run(question)
        if result:
            turn = {"question": question, "result": result}
            history.append(turn)
            show_result(turn, diagnostic)
