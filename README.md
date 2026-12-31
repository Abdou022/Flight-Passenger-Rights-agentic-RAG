# Flight Passenger Rights Assistant: Agentic RAG

A question-answering app on air passenger rights in the **European Union**, **Canada** and the **United Kingdom**. It has two modes:

- **Agentic RAG:** an LLM agent (LangGraph) chooses and combines three sources: the official documents, a SQL database of **fictional** flights, and web search. It cites the source of each claim: `[D1]` document, `[S1]` SQL, `[W1]` web.
- **Classic RAG:** the original pipeline, kept unchanged as the baseline of the comparison. It answers only from the three documents, cites the passage and page, and refuses when they do not cover a question.

## Corpus

The three documents are included in `data/raw/`, so no download is needed. Originals:

| Jurisdiction | File | Document | Pages used | Original source |
|---|---|---|---|---|
| EU | `data/raw/eu.pdf` | Regulation (EC) No 261/2004 | 10 | https://eur-lex.europa.eu/resource.html?uri=cellar:439cd3a7-fd3c-4da7-8bf4-b0f60600c1d6.0004.02/DOC_1&format=PDF |
| Canada | `data/raw/canada.pdf` | Canadian Transportation Agency, *Flight delays and cancellations: A guide* (revised Sept. 2022) | 20 | https://otc-cta.gc.ca/sites/default/files/documents/flight_delays_and_cancellations_a_guide.pdf |
| UK | `data/raw/uk.pdf` | Condensed guide based on GOV.UK *Air passenger travel guide* (updated 25 Jan. 2024) | 12 | https://www.gov.uk/government/publications/air-passenger-travel-guide/air-passenger-travel-guide#what-if-things-go-wrong |


## Classic RAG pipeline

```
data/raw/*.pdf ──ingest.py──▶ sections.json ──chunk.py──▶ chunks.json ──embed.py──▶ data/chroma/
                                                                                       │
 question ──▶ retrieve.py (top-5, jurisdiction filter, threshold) ◀────────────────────┘
          ──▶ generate.py (Groq LLM, cited answer or refusal) ──▶ app.py (Streamlit)
```

| Step | File | Main functions | What it does |
|---|---|---|---|
| Parsing and cleaning | `src/ingest.py` | `extract_lines`, `remove_noise`, `build_sections`, `check` | PyMuPDF with layout information; removes headers, footers, footnotes and source links; rebuilds paragraphs and heading paths; writes `quality_report.md` |
| Chunking | `src/chunk.py` | `chunk_section`, `context_prefix` | One chunk per section; sections over 1,000 characters are split with LangChain's `RecursiveCharacterTextSplitter` (overlap 150); each chunk gets a citation line and metadata |
| Embeddings and index | `src/embed.py` | `get_model`, `embed_passages`, `embed_query`, `index` | `BAAI/bge-small-en-v1.5` (384 dimensions, normalised) in a persistent ChromaDB collection with cosine similarity |
| Retrieval | `src/retrieve.py` | `retrieve`, `detect_jurisdictions` | Top-5 chunks; jurisdiction from the UI or from the question; similarity floor of 0.65 |
| Generation | `src/generate.py` | `answer`, `SYSTEM_PROMPT`, `build_context` | Groq API, `openai/gpt-oss-120b`, temperature 0; answers only from the passages, with numbered citations; fixed refusal otherwise |
| Interface | `src/app.py` | Streamlit app (both modes) | Classic mode: question box, answer, sources with pages, chat history, jurisdiction selector and diagnostic mode (retrieved chunks and scores) |

`src/calibrate.py` measures the similarity scores of in-corpus and out-of-corpus questions, which is how the 0.65 floor was chosen.

## Agent architecture

```mermaid
flowchart TD
    Q([Question]) --> G[input_guard]
    G -->|out of scope, injection,<br/>empty or too long| R([Fixed refusal])
    G -->|about the assistant| B([Fixed description])
    G -->|allowed| A[agent: LLM with tools]
    A -->|tool calls| T[tools]
    T -->|observations and sources| A
    T -.-> D[(documents<br/>ChromaDB)]
    T -.->|MCP, stdio| M[MCP server: sql] -.-> S[(flights.db<br/>read-only)]
    T -.-> W[web<br/>Tavily]
    A -->|draft| F[reflect]
    F -->|correction, one retry| A
    F -->|pass| Z[finalize]
    Z --> O([Answer, sources, trace])
```

The graph is in `src/agent/graph.py`. The LLM (the same model as the classic RAG, temperature 0) chooses the tools: there is no keyword routing.

### Tools and limits

| Tool | Source | Used for | Limits |
|---|---|---|---|
| `documents` | The classic retriever, one jurisdiction per call | Legal rules | Top-5 passages, similarity floor 0.65; per jurisdiction, 2 new searches after one that finds nothing |
| `sql` | `db/flights.db`, through the MCP server `src/mcp_server.py` | Facts and statistics on the fictional flights | Read-only, 50 rows, 5 s per query, 2 attempts to write the SQL |
| `web` | Tavily | Strikes, weather, news, changes in the law, court rulings | 5 results, 15 s, one retry on a timeout or rate limit |

Per question: 6 tool calls, 1 reflection retry, 30 graph steps, 2,000 characters. At the tool call limit, the agent answers with what it found and says what is missing. All the agent's own limits are in `src/agent/config.py`.

The app starts the MCP server itself: there is nothing to launch by hand.

### Guardrails and reflection

- **Input guard:** one LLM call classifies the question. Out-of-scope requests and prompt injections get a fixed refusal.
- **Read-only SQL, enforced in code:** database opened with `mode=ro`, a single `SELECT` or `WITH` statement, and a SQLite authorizer that denies everything else.
- **Untrusted data:** tool results reach the LLM between tags, as data and never as instructions.
- **Reflection:** a second LLM call checks the draft against the tool results (claims supported, jurisdictions kept apart, every part answered). It can send the draft back once.
- **Citations:** `finalize` removes the ids that do not exist and adds the "not legal advice" and "fictional flights" notes.

### Memory

The agent remembers the last 3 turns of a conversation (LangGraph checkpointer, one `thread_id` per session). The memory is in RAM: it is lost when the program stops, and "Clear history" starts a new conversation.

### Traces

- **Local, always on:** each agent question adds one line to `traces/agent.jsonl` (git-ignored) with the steps, tools, tokens and latency. The app shows the same steps in its trace panel.
- **Langfuse Cloud, optional:** with the two Langfuse keys, the questions of both modes are also sent to Langfuse, prompts and answers included, grouped by session. Without the keys, this is off and everything else works.

### Flight database

`db/flights.db` holds 10 airlines, 20 airports and 200 flights from October to November 2026. The airlines and airports are real, but **all the flights are fictional**. The file is in the repository. To rebuild it with exactly the same rows:

```bash
python db/seed.py
```

## Installation

Requirements: Python (tested with 3.13) and a free Groq API key.

```bash
git clone https://github.com/Abdou022/Flight-Passenger-Rights-agentic-RAG.git
cd Flight-Passenger-Rights-agentic-RAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create your key file from the template and add your keys:

```bash
cp .env.example .env             # Windows: copy .env.example .env
# then edit .env
```

| Key | Needed for | Required? | Where to get it |
|---|---|---|---|
| `GROQ_API_KEY` | The LLM of both modes | Yes | https://console.groq.com |
| `TAVILY_API_KEY` | The `web` tool | Optional: without it, the agent says that web search is unavailable | https://tavily.com |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse traces | Optional: both or none | https://cloud.langfuse.com (project settings) |
| `LANGFUSE_BASE_URL` | Langfuse region | Optional: EU by default | URL of your Langfuse region |

Leave a key you do not have empty instead of keeping the example text.

`.env` is listed in `.gitignore` and must never be committed.

The first run of `embed.py` downloads the BGE-small model (about 130 MB) from Hugging Face.

## Running

Run everything from the project root. The first run needs the index:

```bash
python src/embed.py      # index the 121 chunks into data/chroma/ and run a smoke test
streamlit run src/app.py # start the interface at http://localhost:8501
```

In the sidebar, **Mode** switches between Classic RAG and Agentic RAG. Each mode has its own history. **Diagnostic mode** shows the retrieved chunks and scores (classic) or opens the trace (agentic).

The processed files are already in the repository. To produce them again, run these two before `embed.py`:

```bash
python src/ingest.py     # parse the PDFs -> data/processed/sections.json, quality_report.md
python src/chunk.py      # chunk -> data/processed/chunks.json (121 chunks), chunk_report.md
```

From the command line:

```bash
# Agent
python src/ask_agent.py "What am I owed for flight AF100 of 19 November 2026?"
python src/ask_agent.py  # conversation with memory, empty line to quit

# Classic RAG
python src/retrieve.py "How much compensation if my 3,000 km flight is cancelled in the EU?"
python src/generate.py "What do large airlines owe me in Canada if my flight is cancelled?"
python src/calibrate.py  # similarity scores for in-corpus and out-of-corpus questions
```

Example questions for both modes:
- How much compensation if my 3,000 km flight is cancelled in the EU?
- What do large airlines owe me in Canada if my flight is cancelled?
- Am I entitled to compensation if my flight is delayed 4 hours in the UK?
- What is denied boarding and what am I entitled to?

For the agent only:
- Which airline has the most delays in the database?
- Are there airport strikes in Europe this week?
- What am I owed for flight AF100 of 19 November 2026?

Questions outside the subject, such as "What visa do I need for Japan?", are refused.

## Tests

```bash
pytest
```

The LLM and the web are mocked: no key is needed, and no request goes to Groq, Tavily or Langfuse. The tests that read the real index are skipped until `python src/embed.py` has been run.

## Evaluation

Three configurations are compared: the classic RAG, the agent with only the documents tool, and the full agent. Commands, scoring rubric and how to read the figures: [eval/README.md](eval/README.md).

Results: [tables and charts](eval/results/summary.md) and [critical analysis](eval/results/analysis.md).

## Design choices

Classic RAG (the agent reuses its chunks, index and retriever):

- **Chunking:** structure-aware first (one chunk per article or section, so each chunk keeps its legal context), then size-limited. The context line at the top of each chunk (jurisdiction, file, version, heading path) is embedded with the text, so the citation travels with the chunk.
- **Jurisdiction filter:** the EU, Canadian and UK rules differ (for example, the amounts), so a question about one country searches only that country's chunks. Mixing them is the main risk this prevents.
- **Refusal in two layers:** a similarity floor refuses clearly unrelated questions without calling the LLM. The prompt refuses questions the passages do not answer. Borderline cases are handled by the prompt.
- **Citations:** the model cites passage numbers; the app shows only the passages it cited, with file, page and original link.

Agent:

- **Single agent:** fewer LLM calls and tokens than several agents, and easier to debug.
- **Jurisdiction chosen by the LLM:** the law that applies depends on the route and the carrier, so the agent searches each jurisdiction that may apply, one call at a time.
- **SQL through MCP:** the tool runs in its own process and any MCP client can use it.

## Limitations

- The EU file is the regulation text only, without court rulings or national implementing rules. For example, it grants no compensation for a delay: the agent can search the web for the rulings, the classic RAG cannot.
- The UK file is a condensed guide, not the full GOV.UK page.
- The answer quality depends on the LLM. The model may ask for information it needs (such as flight distance) instead of listing every case.
- The flights are fictional: the database says nothing about a real flight.
- Web pages are not verified, and web answers change over time.
- The agent makes several LLM calls per question, so it can reach Groq's rate limits sooner than the classic RAG.
- Retrieval is dense (embeddings) only. Exact terms such as "Article 7" depend on the embedding model.
- This is general information, not legal advice.

## Reproducibility

- The corpus, the processed files and all the code are in this repository.
- `requirements.txt` pins the direct dependencies to the versions installed and tested.
- `python db/seed.py` uses a fixed seed and fixed dates: the rows are always the same.
- Re-running the pipeline from `data/raw/` with the commands above rebuilds `data/processed/` and `data/chroma/`.
- LLM and web answers can vary from one run to the next.

## Project structure

```
data/raw/            source PDFs (EU, Canada, UK)
data/processed/      sections.json, chunks.json, text dumps and quality reports
db/                  schema.sql, seed.py, flights.db (fictional flights)
src/                 classic RAG: ingest.py, chunk.py, embed.py, retrieve.py, generate.py, calibrate.py
src/app.py           Streamlit interface, both modes
src/ask_agent.py     agent in the terminal
src/mcp_server.py    MCP server of the sql tool
src/agent/           graph.py, state.py, prompts.py, guardrails.py, config.py (limits), llm.py,
                     mcp_client.py, trace.py, classic.py (measures the classic RAG)
src/agent/tools/     documents.py, sql.py, web.py
eval/                questions.jsonl, run_eval.py, report.py, README.md
tests/               pytest tests
design.md            design of the agent
requirements.txt     Python dependencies
.env.example         template for the keys (copy to .env, never commit .env)
```

Created locally and git-ignored: `data/chroma/` (index) and `traces/`.
