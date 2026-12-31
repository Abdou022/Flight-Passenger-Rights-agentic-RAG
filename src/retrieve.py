"""Retrieval: top-k chunks from Chroma, with jurisdiction filtering and an answerability check.

Usage (from the project root):  python src/retrieve.py "your question"
"""
import re
import sys

from embed import embed_query, get_collection

TOP_K = 5
# Floor on the best chunk's similarity. It only catches clearly unrelated questions
# (carbonara, capital cities...) without calling the LLM: in src/calibrate.py the
# in-corpus questions scored >= 0.716 and the unrelated ones <= 0.632. Borderline
# questions (e.g. a train refund in France, 0.716) are refused by the LLM prompt.
THRESHOLD = 0.65

# Words in a question that name a jurisdiction. Several can match ("EU vs UK").
JURISDICTION_PATTERNS = {
    "EU": r"\b(eu|e\.u\.|europe|european|european union|eu261|261/2004)\b",
    "Canada": r"\b(canada|canadian|appr|cta)\b",
    "UK": r"\b(uk|u\.k\.|united kingdom|britain|british|england|scotland|wales|uk261|gov\.uk)\b",
}


def detect_jurisdictions(question):
    """Jurisdictions named in the question, e.g. ['EU'] or ['EU', 'UK']; [] if none."""
    q = question.lower()
    return [j for j, pattern in JURISDICTION_PATTERNS.items() if re.search(pattern, q)]


def retrieve(question, k=TOP_K, jurisdictions=None, threshold=THRESHOLD, collection=None):
    """Return {"chunks": [...], "jurisdictions": [...], "answerable": bool}.

    jurisdictions: list chosen by the user in the interface; if empty or None, the
    jurisdictions named in the question are used; if there are none, all are searched.
    Each chunk is {id, text, metadata, similarity} (similarity = 1 - cosine distance).
    """
    collection = collection or get_collection()
    used = list(jurisdictions or detect_jurisdictions(question))
    where = None
    if len(used) == 1:
        where = {"jurisdiction": used[0]}
    elif len(used) > 1:
        where = {"jurisdiction": {"$in": used}}

    if len(used) > 1:
        # A comparison question: take the best chunks of EACH jurisdiction so one
        # of them cannot crowd the others out of the top k.
        per_side = max(2, -(-k // len(used)))
        hits = []
        for j in used:
            hits += _query(collection, question, per_side, {"jurisdiction": j})
        hits.sort(key=lambda c: c["similarity"], reverse=True)
        hits = hits[:max(k, per_side * len(used))]
    else:
        hits = _query(collection, question, k, where)

    best = hits[0]["similarity"] if hits else 0.0
    return {"chunks": hits, "jurisdictions": used, "answerable": best >= threshold}


def _query(collection, question, n, where):
    res = collection.query(
        query_embeddings=[embed_query(question)], n_results=n, where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": i, "text": doc, "metadata": meta, "similarity": 1 - dist}
        for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                      res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How much compensation for a 3,000 km flight delayed 4 hours in the EU?"
    result = retrieve(question)
    print(f"jurisdictions: {result['jurisdictions'] or 'all'} | answerable: {result['answerable']}")
    for c in result["chunks"]:
        m = c["metadata"]
        print(f"  sim {c['similarity']:.3f}  {m['jurisdiction']:6} p.{m['page_start']}  {m['heading_path'][:70]}")
