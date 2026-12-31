"""Documents tool: passages of the official guides, through the classic retriever."""
import threading
from typing import Literal

from langchain_core.tools import tool

from embed import CHROMA_DIR, get_collection
from retrieve import retrieve

# Jurisdiction codes shown to the LLM -> values stored in the index
JURISDICTIONS = {"EU": "EU", "UK": "UK", "CA": "Canada"}
# LangGraph runs parallel tool calls in threads, and opening Chroma twice at once fails.
_one_at_a_time = threading.Lock()


def _failure(message):
    return {"ok": False, "results": [], "sources": [], "error": message}


def _pages(meta):
    """Same page format as the classic app: p.3 or pp.3-4."""
    if meta["page_start"] == meta["page_end"]:
        return f"p.{meta['page_start']}"
    return f"pp.{meta['page_start']}-{meta['page_end']}"


@tool
def documents(query: str, jurisdiction: Literal["EU", "UK", "CA"]) -> dict:
    """Search the official air passenger rights documents of ONE jurisdiction.

    Use it for any question about legal rules: compensation amounts and conditions,
    refunds, re-routing, meals and hotel, delays, cancellations, denied boarding,
    baggage, exceptions and how to complain.
    Do NOT use it for data about particular flights, airlines or airports, nor for
    current events or recent changes in the law: it only holds these fixed texts:
    EU = Regulation (EC) No 261/2004, UK = guide based on GOV.UK,
    CA = Canadian Transportation Agency guide.

    To compare jurisdictions, or if several may apply, call it once for each of them.
    Empty results mean that no passage is relevant enough: try again with other words.

    Args:
        query: a short, self-contained question in English, with the useful facts
            (type of disruption, delay length, distance).
        jurisdiction: EU, UK or CA (Canada).
    """
    try:
        with _one_at_a_time:
            # Check the folder first: opening a missing index would silently create an empty one.
            collection = get_collection() if CHROMA_DIR.exists() else None
            if collection is None or collection.count() == 0:
                return _failure("The document index is missing or empty. Build it with: python src/embed.py")
            found = retrieve(query, jurisdictions=[JURISDICTIONS[jurisdiction]], collection=collection)

        results, sources = [], []
        if found["answerable"]:  # the best passage is above the similarity floor
            for chunk in found["chunks"]:
                meta = chunk["metadata"]
                passage = {
                    "text": chunk["text"],
                    "file": meta["source_file"],
                    "pages": _pages(meta),
                    "heading_path": meta["heading_path"],
                    "score": round(chunk["similarity"], 3),
                }
                results.append(passage)
                sources.append({"type": "document", "id": chunk["id"], "url": meta["source_url"],
                                "jurisdiction": meta["jurisdiction"], **passage})
        return {"ok": True, "results": results, "sources": sources, "error": None}
    except Exception as e:
        return _failure(f"Document search failed ({type(e).__name__}): {e}")


# Wrong arguments from the LLM are checked before the function runs: same answer format.
documents.handle_validation_error = lambda e: _failure(
    "Invalid arguments: give a query (text) and a jurisdiction (EU, UK or CA).")
