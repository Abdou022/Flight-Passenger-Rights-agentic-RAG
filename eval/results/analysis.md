# Critical analysis

Figures: `summary.md`. Answers, sources and traces: `answers.jsonl`. Run of 2026-12-30 (UTC),
16 questions, 40 answers. Scores given by an LLM (Claude) with a written rubric, not by an
independent human. With so few questions, one answer moves a rate by 6 to 12 points: these results
show tendencies, not proofs.

## Quality
- **Same documents (A, 8 questions).** The agent is more often correct than the classic RAG
  (1.62 against 1.12 out of 2) but invents as much (1.25 for both). It keeps follow-ups (q03) and
  reads the delay rule correctly (q07), where the classic RAG fails.
- **Full agent (B, 16 questions).** Correctness goes from 0.88 to 1.44 and successful answers from
  3 to 6 out of 16. The gain comes from the SQL questions, their follow-up and the missing flight,
  which the classic RAG cannot answer. The classic RAG refuses them honestly.
- **Web.** Both answer q12: the application date of the reform is also in the version line of the
  EU chunks. This question does not show what the web tool adds.

## Complex questions: no full success for any configuration
- **q13 and q14:** the full agent asked the user for the airports or the delay, although the flight
  number and date were enough to query the database. It called no tool. This is the main weakness:
  the instruction to ask for missing facts won over the instruction to look the flight up. The
  reflection accepted it, because it treats a short question as a valid draft.
- **q15:** it combined SQL, web and documents and found the EUR 600, but forgot the Canadian rules
  and the extraordinary-circumstances exception.
- **q05:** the full agent gave the right rules for the three jurisdictions, with one wrong citation.
- **q06:** no configuration mentioned the possible 50% reduction in the EU.

## Reflection: useful but risky
It sent back 10 of the 22 drafts it checked. It added missing citations (q10, q15) and removed an
unsupported detail (q02) or a wrong citation (q04). It also damaged answers: a false statement in
q01 and a wrong Canadian rule in q05 (documents only), a right citation replaced by a wrong one in
q05 (full agent). The corrected draft is not checked again.

## Cost and latency (B)
| | Classic RAG | Full agent | Ratio |
|---|---|---|---|
| LLM calls | 0.8 | 4.8 | about 6 |
| Tokens (input + output) | 1,513 | 10,237 | about 7 |
| Active time | 0.8 s | 3.7 s | about 4.5 |

- The active time stays acceptable. The Groq limits do not: the full agent waited 45 s per question
  on average, so a user waits about 49 s with this plan.
- The account used at first allows 100 requests per day, about 20 agent questions.

## Conclusion
The agent is worth its cost when a question needs data that the documents do not hold. For a simple
rule question, the classic RAG gives a similar answer with about 6 times fewer LLM calls. Combining
sources, the main promise of the agent, worked in q15 but is not reliable yet.

## Improvements, by priority
1. Never ask the user for a fact that a tool can give, and make the reflection check it.
2. Check the corrected draft, or keep the first one when the correction is not better.
3. Send simple questions to the classic RAG, to save calls.
4. More questions, scored by several people.

## Fix made after the evaluation
The results above are those of the version before this fix. Improvement 1 was then applied
(`prompts.py`: rule 5 of the agent and the reflection). It was tested live on three new questions,
not on the evaluation questions: AF104 of 22 October (cancelled) and EK148 of 5 October (denied
boarding) were looked up in the database and answered from two sources, and a question without any
flight still made the agent ask for details. One run of each: encouraging, not a measure.
In the first case the reflection again asked to remove a correct statement (that EU law applies).
