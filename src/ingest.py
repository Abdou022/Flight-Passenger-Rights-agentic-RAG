"""Parse, clean, structure and verify the corpus.

Usage (from the project root):  python src/ingest.py
Input : data/raw/{eu,canada,uk}.pdf
Output: data/processed/sections.json, <doc_id>.txt, quality_report.md
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

# One entry per document: its metadata is copied onto every section.
DOCS = {
    "eu": {
        "file": "eu.pdf", "jurisdiction": "EU",
        "title": "Regulation (EC) No 261/2004",
        "version": "2004 (amending Regulation 2026/2202 applies from 23 October 2027)",
        "source_url": "https://eur-lex.europa.eu/resource.html?uri=cellar:439cd3a7-fd3c-4da7-8bf4-b0f60600c1d6.0004.02/DOC_1&format=PDF",
        "pages": None,
        "must_contain": ["EUR 250", "EUR 400", "EUR 600", "Article 7"],
    },
    "canada": {
        "file": "canada.pdf", "jurisdiction": "Canada",
        "title": "Flight delays and cancellations: A guide",
        "version": "Revised September 2022",
        "source_url": "https://otc-cta.gc.ca/sites/default/files/documents/flight_delays_and_cancellations_a_guide.pdf",
        "pages": (3, 20),  # skip cover, table of contents and legal annex
        "must_contain": ["$400", "$700", "$1,000", "$125"],
    },
    "uk": {
        "file": "uk.pdf", "jurisdiction": "UK",
        "title": "Air passenger travel guide: summary of passenger rights",
        "version": "Updated 25 January 2024",
        "source_url": "https://www.gov.uk/government/publications/air-passenger-travel-guide/air-passenger-travel-guide#what-if-things-go-wrong",
        "pages": None,
        "must_contain": ["£220", "£350", "£520", "7 days", "ATOL"],
    },
}

BULLET = re.compile(r"^[•·▪●◦‣*]\s*")
ARTICLE = re.compile(r"^Article\s+\d+$")
NUMBERED = re.compile(r"^\d{1,2}(\.\d{1,2})?\.?\s+[A-Z]")
# EU articles whose title sits on the same line as the body text
EU_INLINE_TITLES = ("Right of redress", "Report", "Repeal", "Entry into force")
# Front matter and closing notes of the UK file: no passenger rights in them
UK_SKIP = ("Feedback and Contact", "Notes on Use")
NOISE = [re.compile(p, re.I) for p in (
    r"^(page\s*)?\d+(\s*(/|of)\s*\d+)?$",          # page numbers
    r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}",  # browser print header
    r"^(back to top|print this page)$",
    r"^\[Official Journal L 46/\d+\]$|^L\s?46/\d+$|^EN$|^Official Journal of the European (Union|Communities)$|^\d{1,2}\.\d{1,2}\.\d{4}$",
    r"^Canadian Transportation Agency\s*[—–-].*guide\s*\d*$",
)]
UK_END = re.compile(r"^(Help us improve GOV\.UK|Services and information)", re.I)


def normalise(text):
    text = unicodedata.normalize("NFKC", text)  # ligatures, non-breaking spaces
    text = text.replace("­", "").replace("​", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def reading_order(blocks, width):
    """Sort blocks top to bottom, handling two-column pages (e.g. EUR-Lex)."""
    mid = width / 2
    left = [b for b in blocks if b["bbox"][2] <= mid + 10]
    right = [b for b in blocks if b["bbox"][0] >= mid - 10]
    key = lambda b: (round(b["bbox"][1]), b["bbox"][0])
    if len(left) < 3 or len(right) < 3:
        return sorted(blocks, key=key)
    out, l, r = [], [], []
    for b in sorted(blocks, key=key):
        if b in left:
            l.append(b)
        elif b in right:
            r.append(b)
        else:  # full-width block: flush both columns first
            out += l + r + [b]
            l, r = [], []
    return out + l + r


def extract_lines(path, page_range):
    """Return one dict per text line with page number and layout information."""
    lines = []
    with pymupdf.open(path) as pdf:
        first, last = page_range or (1, len(pdf))
        for number in range(first, min(last, len(pdf)) + 1):
            page = pdf[number - 1]
            height = page.rect.height
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            blocks = page.get_text("dict", flags=flags)["blocks"]
            for block_no, block in enumerate(reading_order(blocks, page.rect.width)):
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    text = normalise("".join(s["text"] for s in line["spans"]))
                    if not spans or not text:
                        continue
                    y = line["bbox"][1]
                    lines.append({
                        "page": number, "block": block_no, "text": text,
                        "size": round(max(s["size"] for s in spans), 1),
                        "bold": all(s["flags"] & 16 or "Bold" in s["font"] for s in spans),
                        "margin": y < height * 0.09 or y > height * 0.90,
                    })
    return lines


def remove_noise(lines, doc_id):
    """Drop headers/footers, page numbers, footnotes and source-link blocks."""
    shape = lambda t: re.sub(r"\d+", "#", t.lower())
    pages = len({l["page"] for l in lines})
    seen = Counter(x for _, x in {(l["page"], shape(l["text"])) for l in lines if l["margin"]})
    repeated = {x for x, n in seen.items() if n > 1 and n >= pages * 0.5}
    body = body_size(lines)
    kept, removed = [], []
    source_block, footnote = None, False
    for line in lines:
        text, key = line["text"], (line["page"], line["block"])
        if doc_id == "uk" and UK_END.match(text):
            break
        if doc_id == "uk" and text.startswith("Source:"):
            source_block = key
        # EU page 1 has a footnote fragment set in body-size type
        if doc_id == "eu" and text.startswith("E, 11.12.2003"):
            footnote = True
        noisy = (
            footnote or key == source_block
            or any(p.search(text) for p in NOISE)
            or (line["margin"] and not BULLET.fullmatch(text)
                and (shape(text) in repeated or text.startswith("http")))
            or (doc_id == "eu" and line["size"] < body - 1)  # footnotes
        )
        if footnote and text.endswith("p. 5."):
            footnote = False
        (removed if noisy else kept).append(line)
    return kept, removed


def body_size(lines):
    sizes = Counter()
    for l in lines:
        sizes[l["size"]] += len(l["text"])
    return sizes.most_common(1)[0][0]


def is_heading(line, body):
    text = line["text"]
    if len(text) > 90 or BULLET.match(text) or text.endswith((".", ";", ",")):
        return False
    if not (text[0].isupper() or NUMBERED.match(text)):
        return False
    return line["size"] >= body + 1 or line["bold"]


def join(paragraph, text):
    if not paragraph:
        return text
    words = paragraph.split()
    if words[-1].startswith("http") and (" " not in text or "/" in text.split()[0]):
        return paragraph + text
    if re.search(r"[a-z]-$", paragraph) and text[:1].islower():
        # Keep real compounds (re-routed); otherwise undo the line-break hyphen.
        if re.search(r"\b(re|non|pre|post|self|co)-$", paragraph):
            return paragraph + text
        return paragraph[:-1] + text
    return f"{paragraph} {text}"


def build_sections(lines, doc_id, meta):
    """Group lines into sections that remember their full heading path."""
    body = body_size(lines)
    sections, paragraphs, pages = [], [], []
    stack = []  # open headings as (font size, text), outermost first
    previous, last_was_heading, need_title = None, False, False
    if doc_id == "eu":
        stack = [(0, "Preamble (recitals, explanatory)")]

    def flush():
        text = "\n".join(re.sub(r"  +", " ", p) for p in paragraphs).strip()
        path = [h for _, h in stack if not h.startswith("UK Air Passenger Rights")] or ["Introduction"]
        skip = doc_id == "uk" and (
            not any(NUMBERED.match(h) for h in path)
            or any(x in path[0] for x in UK_SKIP))
        if text and not skip:
            sections.append({
                "id": f"{doc_id}-{len(sections) + 1:03d}", "doc_id": doc_id,
                "jurisdiction": meta["jurisdiction"], "title": meta["title"],
                "version": meta["version"], "source_file": meta["file"],
                "source_url": meta["source_url"],
                "section": path[0], "subsection": " > ".join(path[1:]) or None,
                "heading_path": " > ".join(path),
                "page_start": min(pages), "page_end": max(pages), "text": text,
            })
        paragraphs.clear()
        pages.clear()

    for line in lines:
        text = line["text"]
        if doc_id == "eu":
            if ARTICLE.match(text):
                flush()
                stack, need_title = [(0, text)], True
                continue
            if need_title:
                need_title = False
                inline = next((t for t in EU_INLINE_TITLES if text.startswith(t)), None)
                stack = [(0, f"{stack[0][1]}: {inline or text}")]
                text = text[len(inline):].strip() if inline else ""
                if not text:
                    continue
        elif (last_was_heading and previous["page"] == line["page"]
                and line["size"] == previous["size"] and line["size"] >= body + 1
                and not NUMBERED.match(text)):
            stack[-1] = (stack[-1][0], join(stack[-1][1], text))
            previous = line
            continue
        elif is_heading(line, body):
            size = line["size"]
            flush()
            # Canada styles these like their parent heading; nest them below it
            if doc_id == "canada" and text in ("Large airlines", "Small airlines"):
                size -= 0.1
            while stack and stack[-1][0] <= size:
                stack.pop()
            stack.append((size, text))
            last_was_heading, previous = True, line
            continue

        starts_new = (
            not paragraphs
            or BULLET.match(text)
            or re.match(r"^Step \d", text)
            or (re.match(r"^(\d{1,2}\.|\([a-z]{1,3}\)|\(\d{1,2}\))\s", text)
                and not paragraphs[-1].endswith("under"))
            or (previous and previous["page"] == line["page"] and previous["block"] != line["block"]
                and paragraphs[-1].endswith((".", ":", ";")))
        )
        text = BULLET.sub("- ", text)
        if starts_new:
            paragraphs.append(text)
        else:
            paragraphs[-1] = join(paragraphs[-1], text)
        pages.append(line["page"])
        previous, last_was_heading = line, False
    flush()
    return sections


def check(doc_id, meta, sections, removed):
    """Return report lines; every warning needs a human look."""
    text = "\n".join(f"{s['heading_path']} {s['text']}" for s in sections)
    warnings = [f"expected text not found: {x!r}" for x in meta["must_contain"] if x not in text]
    if "�" in text:
        warnings.append("unreadable characters (U+FFFD) found")
    if len(text) < 1000:
        warnings.append("very little text: scanned PDF or wrong page range?")
    for leftover in ("[Official Journal", "Source: Section", "PDF page", "OJ C "):
        if leftover in text:
            warnings.append(f"leftover noise: {leftover!r}")
    if doc_id == "eu":
        found = sum(s["section"].startswith("Article ") for s in sections)
        if found != 19:
            warnings.append(f"expected 19 articles, found {found}")
    short = [s["id"] for s in sections if len(s["text"]) < 60]
    long = [s["id"] for s in sections if len(s["text"]) > 4000]
    if short:
        warnings.append(f"very short sections: {', '.join(short)}")
    if long:
        warnings.append(f"long sections (chunking will split them): {', '.join(long)}")
    report = [f"## {doc_id}", f"- sections: {len(sections)}", f"- characters: {len(text)}",
              f"- noise lines removed: {len(removed)}"]
    report += [f"- WARNING: {w}" for w in warnings] or ["- no warnings"]
    report += ["", "Headings detected:"]
    report += [f"- {s['id']} p.{s['page_start']}-{s['page_end']}: {s['heading_path']}" for s in sections]
    report += ["", "Removed lines (check that nothing useful is here):"]
    report += [f"- {t!r} x{n}" for t, n in Counter(l["text"] for l in removed).most_common(30)]
    return report + [""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    everything, report = [], ["# Ingestion quality report", ""]
    for doc_id, meta in DOCS.items():
        path = RAW / meta["file"]
        if not path.exists():
            report += [f"## {doc_id}", f"- WARNING: missing file {path.name}", ""]
            continue
        lines, removed = remove_noise(extract_lines(path, meta["pages"]), doc_id)
        if not lines:
            report += [f"## {doc_id}", "- WARNING: no extractable text", ""]
            continue
        sections = build_sections(lines, doc_id, meta)
        everything += sections
        (OUT / f"{doc_id}.txt").write_text("\n\n".join(
            f"=== {s['id']} | p.{s['page_start']} | {s['heading_path']}\n{s['text']}"
            for s in sections), encoding="utf-8")
        report += check(doc_id, meta, sections, removed)
    (OUT / "sections.json").write_text(json.dumps(everything, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "quality_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
