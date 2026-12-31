"""Structure-aware chunking: one chunk per section, long sections split further.

Usage (from the project root):  python src/chunk.py
Input : data/processed/sections.json   (written by src/ingest.py)
Output: data/processed/chunks.json      (list of {id, text, metadata})
        data/processed/chunk_report.md
"""
import json
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

CHUNK_SIZE = 1000     # characters of section text per chunk
CHUNK_OVERLAP = 150   # characters shared by neighbouring parts of one section
REPORT_LIMIT = 1200   # chunks longer than this (prefix included) are flagged

# Paragraph > line > sentence > word, so cuts fall on the most natural boundary.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)

REQUIRED = {"id", "doc_id", "jurisdiction", "source_file", "source_url",
            "version", "heading_path", "page_start", "page_end", "text"}


def context_prefix(section):
    """Line placed at the top of every chunk so it carries its own citation context."""
    return (f"[{section['jurisdiction']} | {section['source_file']} | "
            f"{section['version']} | {section['heading_path']}]")


def chunk_section(section):
    """Return the chunks for one section, each with its metadata."""
    body_parts = (
        splitter.split_text(section["text"])
        if len(section["text"]) > CHUNK_SIZE
        else [section["text"]]
    )
    prefix = context_prefix(section)
    total = len(body_parts)
    chunks = []
    for index, body in enumerate(body_parts, start=1):
        chunks.append({
            "id": f"{section['id']}-{index:02d}",
            "text": f"{prefix}\n{body.strip()}",
            "metadata": {
                # Chroma accepts only str, int, float or bool values, so no lists.
                "chunk_id": f"{section['id']}-{index:02d}",
                "section_id": section["id"],
                "jurisdiction": section["jurisdiction"],
                "source_file": section["source_file"],
                "source_url": section["source_url"],
                "version": section["version"],
                "heading_path": section["heading_path"],
                "page_start": int(section["page_start"]),
                "page_end": int(section["page_end"]),
                "chunk_index": index,
                "chunk_count": total,
            },
        })
    return chunks


def main():
    sections = json.loads((PROCESSED / "sections.json").read_text(encoding="utf-8"))
    if sections and not REQUIRED.issubset(sections[0]):
        missing = REQUIRED - set(sections[0])
        raise SystemExit(f"sections.json is from an older ingest.py (missing {sorted(missing)}). "
                         "Re-run: python src/ingest.py")

    chunks = [c for s in sections for c in chunk_section(s)]
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    assert all(c["text"].strip() for c in chunks), "empty chunk"

    (PROCESSED / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    lengths = sorted(len(c["text"]) for c in chunks)
    per_doc = Counter(c["metadata"]["jurisdiction"] for c in chunks)
    split = [s["id"] for s in sections if len(s["text"]) > CHUNK_SIZE]
    long_chunks = [c["id"] for c in chunks if len(c["text"]) > REPORT_LIMIT]
    report = [
        "# Chunk report", "",
        f"- sections in: {len(sections)}",
        f"- chunks out: {len(chunks)}",
        f"- sections split into parts: {len(split)} ({', '.join(split) or 'none'})",
        f"- chunk length (chars, prefix included): min {lengths[0]}, "
        f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}",
        f"- chunks per jurisdiction: {dict(per_doc)}",
        f"- chunks over {REPORT_LIMIT} chars: {len(long_chunks)}"
        + (f" ({', '.join(long_chunks)})" if long_chunks else ""),
        "",
        "## Sample chunk",
        "```", chunks[0]["text"][:600], "```",
    ]
    (PROCESSED / "chunk_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
