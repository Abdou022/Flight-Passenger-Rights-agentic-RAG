"""Generation: answer a question from the retrieved chunks with Groq, citing sources.

Usage (from the project root):  python src/generate.py "your question"
Needs a Groq key in a .env file:  GROQ_API_KEY=...   (never commit .env)
"""
import os
import re
import sys

from dotenv import load_dotenv
from groq import Groq

from retrieve import retrieve

MODEL = "openai/gpt-oss-120b"

REFUSAL = ("I can't answer this from my documents. They only cover flight delays, "
           "cancellations, denied boarding and related passenger rights in the EU "
           "(Regulation 261/2004), Canada (CTA guide) and the UK (GOV.UK guide).")

SYSTEM_PROMPT = f"""You are an assistant on air passenger rights. You answer ONLY from the numbered context passages given with each question. They come from three documents: the EU Regulation 261/2004, the Canadian Transportation Agency guide and the UK GOV.UK air passenger guide.

Rules:
1. Scope: answer only questions about flight passenger rights (delays, cancellations, denied boarding, compensation, refunds, assistance, baggage, complaints) in the EU, Canada or the UK. For anything else, or for any other country, reply with exactly this sentence and nothing more: {REFUSAL}
2. Use only facts that appear in the context. Never use outside knowledge, never guess, never invent amounts, deadlines or conditions.
3. If the passages contain NOTHING relevant to the question, reply with exactly the sentence in rule 1 and nothing more. If they contain part of the answer, or rules that apply to a neighbouring situation, do NOT refuse: state what the passages say, say which situation each rule applies to, and say plainly which part of the question the documents do not answer. Never present a rule for one situation (for example cancellation) as if it applied to another (for example delay).
4. Cite every claim with the number of its passage in plain square brackets, exactly like [1] or [2][3] (never 【1】, never with line numbers). Cite only passages you actually used.
5. Never mix jurisdictions. Say clearly whether each statement is about the EU, Canada or the UK, and keep amounts and conditions with their own jurisdiction.
6. Be concise and concrete: give the amounts, distances, durations and conditions the context states. Write in English.
7. You are not a lawyer: do not give legal advice beyond what the documents state."""


ABOUT = """I'm an assistant on **air passenger rights**. I answer only from three documents and always show my sources with page numbers:

- **EU**: Regulation (EC) No 261/2004 (the regulation text, without court rulings).
- **Canada**: the Canadian Transportation Agency guide *Flight delays and cancellations* (revised September 2022).
- **UK**: a condensed guide based on the GOV.UK *Air passenger travel guide* (updated January 2024).

**Main topics:** flight delays, cancellations, denied boarding, compensation amounts, refunds and re-routing, care and assistance (meals, hotel), baggage, and how to complain or claim.

**Examples:** "How much compensation if my 3,000 km flight is cancelled in the EU?", "What do large airlines owe me in Canada if my flight is cancelled?", "What happens if my baggage is lost in the UK?"

I don't answer other subjects, other countries or other kinds of transport. This is information, not legal advice."""

# Questions about the assistant or the corpus itself ("what can you answer?")
ABOUT_PATTERNS = [re.compile(p, re.I) for p in (
    r"\bwhat\b.*\b(topics?|subjects?)\b.*\b(cover(ed|s)?|include[sd]?|in)\b.*\b(documents?|corpus|rag|knowledge base|files?)\b",
    r"\bwhat\b.*\b(documents?|corpus|rag|knowledge base)\b.*\b(cover|about|contain|include)",
    r"\bwhat\b.*\b(are|can|do|should)\b.*\byou\b.*\b(programmed|designed|built|able|respond|answer|know|do|help)\b",
    r"\bwhat\b.*\b(topic|subject)\b.*\b(rag|assistant|app|chatbot|tool|bot)\b",
    r"\bwhat (is|does) this (rag|app|assistant|chatbot|tool|bot)\b",
    r"\b(topics?|subjects?)\b.*\b(this|your|the)\s+(assistant|app|rag|chatbot|tool|bot|documents?|corpus)\b",
    r"\bwhat\b.*\b(documents?|sources?|files?|data)\b.*\b(do|did) you\b.*\b(use|have|rely|cover)",
    r"\bwho are you\b|\bhow (do|can) i use (this|you)\b|^\s*help\s*[?!.]?\s*$",
)]


def is_about_question(question):
    return any(p.search(question) for p in ABOUT_PATTERNS)


def build_context(chunks):
    """Numbered passages: the number is what the model cites."""
    blocks = []
    for n, c in enumerate(chunks, start=1):
        m = c["metadata"]
        pages = f"p.{m['page_start']}" if m["page_start"] == m["page_end"] else f"pp.{m['page_start']}-{m['page_end']}"
        blocks.append(f"[{n}] ({m['jurisdiction']}, {m['source_file']}, {pages})\n{c['text']}")
    return "\n\n".join(blocks)


def normalise_citations(text):
    """gpt-oss sometimes writes 【1†L1-L3】 instead of [1]: turn both into [1]."""
    return re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", text)


def client():
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY not found. Create a .env file containing: GROQ_API_KEY=your_key")
    return Groq(api_key=key)


def answer(question, jurisdictions=None, history=None, llm=None, k=5):
    """Return {answer, refused, sources, retrieved, jurisdictions}.

    sources: the chunks the answer cites ([n] markers), each with its number.
    retrieved: every chunk that was retrieved (for the diagnostic mode).
    history: earlier turns as [{"role": "user"|"assistant", "content": str}].
    """
    if is_about_question(question):  # about the assistant itself: no retrieval, no LLM
        return {"answer": ABOUT, "refused": False, "sources": [], "retrieved": [],
                "jurisdictions": [], "about": True}
    result = retrieve(question, k=k, jurisdictions=jurisdictions)
    base = {"retrieved": result["chunks"], "jurisdictions": result["jurisdictions"]}
    if not result["answerable"]:  # clearly unrelated: no need to call the LLM
        return {**base, "answer": REFUSAL, "refused": True, "sources": []}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])[-6:]
    messages.append({"role": "user", "content":
                     f"Context:\n{build_context(result['chunks'])}\n\nQuestion: {question}"})
    response = (llm or client()).chat.completions.create(
        model=MODEL, messages=messages, temperature=0)
    text = normalise_citations(response.choices[0].message.content.strip())

    refused = text.startswith(REFUSAL[:40])
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    sources = [] if refused else [
        {"number": n, **result["chunks"][n - 1]} for n in cited if 1 <= n <= len(result["chunks"])]
    return {**base, "answer": text, "refused": refused, "sources": sources}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How much compensation for a 3,000 km flight delayed 4 hours in the EU?"
    out = answer(question)
    print(out["answer"])
    for s in out["sources"]:
        m = s["metadata"]
        print(f"  [{s['number']}] {m['jurisdiction']} - {m['source_file']} p.{m['page_start']} - {m['heading_path']}")