"""Measure best-chunk similarity for in-corpus and out-of-corpus questions.

Usage (from the project root):  python src/calibrate.py
Use the output to choose THRESHOLD in src/retrieve.py: pick a value between the
highest out-of-corpus score and the lowest in-corpus score.
"""
from retrieve import retrieve

IN_CORPUS = [
    "How much compensation for a 3,000 km flight delayed 4 hours in the EU?",
    "What do large airlines owe me in Canada if my flight is cancelled?",
    "Do I get a refund from a UK airline if my flight is cancelled?",
    "What is denied boarding and what am I entitled to?",
    "Can an airline refuse compensation because of extraordinary circumstances?",
    "How long do I have to claim compensation in the UK?",
    "What happens if my baggage is lost or delayed?",
    "Am I entitled to meals and hotel during a long delay in Canada?",
    "What are the compensation amounts for small airlines in Canada?",
    "Who do I complain to if the airline rejects my claim in the UK?",
]
OUT_OF_CORPUS = [
    "What visa do I need to travel to Japan?",
    "What is the best time of year to visit Italy?",
    "How do I get a refund for a cancelled train in France?",
    "What is the baggage allowance on a US domestic flight?",
    "How do I claim compensation from a hotel for a bad stay?",
    "What is the capital of Australia?",
    "How do I make a carbonara?",
    "Which airline has the best business class?",
]


def best(question):
    r = retrieve(question, threshold=0)
    return r["chunks"][0]["similarity"], r["chunks"][0]["metadata"]["heading_path"][:50]


def show(title, questions):
    print(f"\n{title}")
    scores = []
    for q in questions:
        s, where = best(q)
        scores.append(s)
        print(f"  {s:.3f}  {q[:62]:62}  -> {where}")
    return scores


if __name__ == "__main__":
    ins = show("IN CORPUS (should be answerable)", IN_CORPUS)
    outs = show("OUT OF CORPUS (should be refused)", OUT_OF_CORPUS)
    print(f"\nlowest in-corpus: {min(ins):.3f} | highest out-of-corpus: {max(outs):.3f}")
    margin = min(ins) - max(outs)
    if margin > 0.02:
        print(f"gap of {margin:.3f}: THRESHOLD = {(max(outs) + min(ins)) / 2:.2f} separates them")
    else:
        print(f"gap of only {margin:.3f}: a threshold alone cannot separate them. Set it just "
              "below the lowest in-corpus score and let the LLM prompt refuse the rest.")
