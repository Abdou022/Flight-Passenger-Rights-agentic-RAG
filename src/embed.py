"""Embed the chunks with BGE-small and index them into a persistent Chroma collection.

Usage (from the project root):  python src/embed.py
Input : data/processed/chunks.json   (written by src/chunk.py)
Output: data/chroma/                 (persistent vector store)
        data/processed/embed_report.md

This module is also imported by the retrieval step, so the model name, the
query prefix and the collection name live here and nowhere else.
"""
import json
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "data" / "chroma"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION = "flight_rights"
# BGE is trained to match a short question to a longer passage: the question gets
# this instruction, the passages get nothing.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32

_model = None


def get_model():
    """Load the embedding model once (downloaded from Hugging Face on first use)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(texts):
    """Vectors for chunks: no prefix, normalised so cosine similarity = dot product."""
    return get_model().encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=len(texts) > BATCH_SIZE
    ).tolist()


def embed_query(question):
    """Vector for a user question: instruction prefix + normalised."""
    return get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()


def get_collection(client=None):
    client = client or chromadb.PersistentClient(path=str(CHROMA_DIR))
    # hnsw:space=cosine makes Chroma return cosine distance (0 = identical).
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def index(chunks, embed=embed_passages, client=None):
    """(Re)build the collection from chunks. Returns the collection."""
    client = client or chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:  # rebuild from scratch so a re-run never leaves stale chunks behind
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = get_collection(client)
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        texts = [c["text"] for c in batch]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed(texts),
            metadatas=[c["metadata"] for c in batch],
        )
    return collection


def main():
    chunks = json.loads((PROCESSED / "chunks.json").read_text(encoding="utf-8"))
    collection = index(chunks)
    count = collection.count()
    assert count == len(chunks), f"indexed {count} of {len(chunks)} chunks"

    dim = len(collection.get(limit=1, include=["embeddings"])["embeddings"][0])
    report = [
        "# Embedding report", "",
        f"- model: {MODEL_NAME} ({dim} dimensions, normalised)",
        f"- collection: {COLLECTION} (cosine) in {CHROMA_DIR.relative_to(ROOT)}",
        f"- chunks indexed: {count}",
    ]
    (PROCESSED / "embed_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))

    # Smoke test: one question per jurisdiction should find its own document first.
    tests = [
        ("How much compensation for a 3,000 km flight delayed 4 hours in the EU?", "EU"),
        ("What do large airlines owe me in Canada if my flight is cancelled?", "Canada"),
        ("Do I get a refund from a UK airline if my flight is cancelled?", "UK"),
    ]
    print("\nSmoke test (top 3 per question):")
    for question, expected in tests:
        res = collection.query(query_embeddings=[embed_query(question)], n_results=3,
                               include=["metadatas", "distances"])
        print(f"\n{question}  (expected {expected})")
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            print(f"  sim {1 - dist:.3f}  {meta['jurisdiction']:6} p.{meta['page_start']}  {meta['heading_path'][:70]}")


if __name__ == "__main__":
    main()
