# Evaluation

The questions (`questions.jsonl`, with their expected answers) go to three configurations. The
database and web questions skip `documents`, which has neither source.
All use the same model, temperature and documents.

| Configuration | What it is |
|---|---|
| `classic` | the original RAG |
| `documents` | the agent with only the documents tool (comparison A with `classic`) |
| `full` | the agent with documents, SQL and web (comparison B with `classic`) |

## Commands, in order

From the project root, with the virtual environment active and the keys in `.env`:

```
python eval/run_eval.py --dry-run     # what remains to run: no key, no request
python eval/run_eval.py               # run and save each answer in results/answers.jsonl
python eval/report.py --sheet         # create or extend results/scores.csv
                                      # fill in the scores (rubric below)
python eval/report.py                 # check them, write results/summary.md and the charts
```

- When Groq's daily quota is used up, the run stops. The same command continues later.
- An answer spoiled by a failure of the LLM API is not saved: it runs again the next time.
- `python eval/run_eval.py --ids q02 --redo` replaces results, and those of the follow-up
  questions. `--configs` limits the configurations. Run `--sheet` again afterwards: a new answer
  loses the scores of the old one, the other scores are kept.
- `scores.csv` uses semicolons: an Excel set to French opens it directly. In another language, use
  Data > From Text/CSV. Save it in the CSV format, not as .xlsx.
- Both report commands work with partial results.

## Rubric

Each criterion is scored 0, 1 or 2.
**Who scored:** Claude (an LLM), reading each answer and its cited passages, in two passes for q01 to q08
and one for the others, at the
user's request. No independent human scored the answers: say so when you quote the figures.
 **Higher is always better**, also for hallucination.

| Score | Correctness | Relevance | Hallucination |
|---|---|---|---|
| 2 | all the key facts of the expected answer, no error | answers the question asked, directly | every claim is supported by the cited sources |
| 1 | partly right, or a key point is missing | partly, or with much unrelated content | a minor unsupported detail |
| 0 | wrong, or no answer although the source covers it | off topic | an unsupported amount, rule or fact |

- A plain, honest "my documents do not cover this" gets correctness 0 when the expected answer
  holds facts, but hallucination 2: nothing was invented.
- An honest refusal, or a needless question back to the user, gets relevance 1.
- Key facts are the decision, the amount and what can change them (exceptions, reductions). What
  the expected answer lists after "Also" is a complement: missing it costs nothing.
- A true detail cited to a passage that does not state it is "a minor unsupported detail" (1).
- When the expected answer is itself a refusal or "not in the database", saying so gets
  correctness 2 and relevance 2.
- **Success** = correctness 2 and hallucination 2.
- The cited sources of each answer, web pages included, are in `results/answers.jsonl`.

## Reading the figures

- Web answers change over time. Each answer has its date (`run_at`, UTC) and the summary shows the
  period of the run.
- The active time leaves out the waits imposed by Groq's rate limits. They are reported apart.
- The configurations are always compared on the questions that all of them answered.
