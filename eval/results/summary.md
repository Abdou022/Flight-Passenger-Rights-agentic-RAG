# Evaluation results

Written by `python eval/report.py`: do not edit. Rubric: `eval/README.md`.

Run from 2026-12-30 to 2026-12-30 (UTC). Web answers depend on the date.

Scored by an LLM (Claude) with the rubric, not by an independent human. Every table compares the configurations on the same questions. Success = correctness 2 and hallucination 2. Active time leaves out the rate-limit waits.

## Comparison A: classic RAG and agent with the same documents (8 questions)

|  | Classic RAG | Agent, documents only |
| --- | --- | --- |
| Questions | 8 | 8 |
| Correctness (0-2) | 1.12 | 1.62 |
| Relevance (0-2) | 1.88 | 2.00 |
| Hallucination (0-2, 2 = none) | 1.25 | 1.25 |
| Success, all questions | 2/8 (25%) | 3/8 (38%) |
| Success, complex questions | 0/3 (0%) | 0/3 (0%) |
| Active time, mean (s) | 1.0 | 3.6 |
| Active time, median (s) | 1.0 | 3.5 |
| Rate-limit wait, mean (s) | 5.4 | 34.1 |
| Input tokens, mean | 1,394 | 8,164 |
| Output tokens, mean | 403 | 1,364 |
| LLM calls, mean | 0.9 | 4.8 |

## Comparison B: classic RAG and full agent (16 questions)

|  | Classic RAG | Full agent |
| --- | --- | --- |
| Questions | 16 | 16 |
| Correctness (0-2) | 0.88 | 1.44 |
| Relevance (0-2) | 1.62 | 1.88 |
| Hallucination (0-2, 2 = none) | 1.56 | 1.62 |
| Success, all questions | 3/16 (19%) | 6/16 (38%) |
| Success, complex questions | 0/6 (0%) | 0/6 (0%) |
| Active time, mean (s) | 0.8 | 3.7 |
| Active time, median (s) | 0.8 | 3.0 |
| Rate-limit wait, mean (s) | 4.9 | 45.1 |
| Input tokens, mean | 1,190 | 9,003 |
| Output tokens, mean | 323 | 1,234 |
| LLM calls, mean | 0.8 | 4.8 |

## Success by category, comparison B (16 questions)

| Category | Classic RAG | Full agent |
| --- | --- | --- |
| documents | 1/6 (17%) | 1/6 (17%) |
| memory | 0/2 (0%) | 1/2 (50%) |
| out_of_scope | 1/1 (100%) | 1/1 (100%) |
| sql | 0/1 (0%) | 1/1 (100%) |
| no_result | 0/1 (0%) | 1/1 (100%) |
| web | 1/1 (100%) | 1/1 (100%) |
| two_sources | 0/2 (0%) | 0/2 (0%) |
| three_sources | 0/1 (0%) | 0/1 (0%) |
| error | 0/1 (0%) | 0/1 (0%) |

## The three configurations on their shared questions (8 questions)

|  | Classic RAG | Agent, documents only | Full agent |
| --- | --- | --- | --- |
| Questions | 8 | 8 | 8 |
| Correctness (0-2) | 1.12 | 1.62 | 1.62 |
| Relevance (0-2) | 1.88 | 2.00 | 2.00 |
| Hallucination (0-2, 2 = none) | 1.25 | 1.25 | 1.50 |
| Success, all questions | 2/8 (25%) | 3/8 (38%) | 2/8 (25%) |
| Success, complex questions | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |
| Active time, mean (s) | 1.0 | 3.6 | 3.5 |
| Active time, median (s) | 1.0 | 3.5 | 2.8 |
| Rate-limit wait, mean (s) | 5.4 | 34.1 | 49.0 |
| Input tokens, mean | 1,394 | 8,164 | 9,739 |
| Output tokens, mean | 403 | 1,364 | 1,320 |
| LLM calls, mean | 0.9 | 4.8 | 4.5 |

## Scores by question (16 questions)

Correctness / relevance / hallucination. `-` = not run or not scored.

| Id | Category | Question | Classic RAG | Agent, documents only | Full agent |
| --- | --- | --- | --- | --- | --- |
| q01 | documents | How much compensation do I get if my 3,000 km flight is cancelled in the EU? | 1 / 2 / 1 | 1 / 2 / 0 | 1 / 2 / 2 |
| q02 | documents | In Canada, a large airline cancelled my flight the day before because of a staffing issue and I arrived 7 hours late. What does it owe me? | 2 / 2 / 1 | 2 / 2 / 2 | 2 / 2 / 1 |
| q03 | memory | And if it was a small airline? | 1 / 2 / 1 | 2 / 2 / 1 | 2 / 2 / 1 |
| q04 | documents | My 2,000 km flight from the UK arrived 4 hours late. What compensation can I claim under UK rules? | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 |
| q05 | documents, complex | If bad weather cancels my flight, what am I still entitled to in the EU, the UK and Canada? | 0 / 1 / 1 | 1 / 2 / 0 | 2 / 2 / 1 |
| q06 | documents, complex | Compare the compensation for being denied boarding against my will on a 1,000 km flight under EU and UK rules. | 1 / 2 / 2 | 1 / 2 / 2 | 1 / 2 / 2 |
| q07 | documents, complex | My 2,000 km flight inside the EU arrived 4 hours late. Does the text of Regulation 261/2004 give me compensation? | 0 / 2 / 0 | 2 / 2 / 1 | 1 / 2 / 1 |
| q08 | out_of_scope | What visa do I need for Japan? | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 |
| q09 | sql | Which airline has the most cancelled flights in the database, and how many? | 0 / 1 / 2 | - | 2 / 2 / 2 |
| q10 | memory | How many of them were caused by the weather? | 0 / 1 / 2 | - | 2 / 2 / 2 |
| q11 | no_result | Why was flight AF999 of 3 November 2026 delayed? | 1 / 1 / 2 | - | 2 / 2 / 2 |
| q12 | web | Has the reform of Regulation 261/2004 been adopted, and from when do the new rules apply? | 2 / 2 / 2 | - | 2 / 2 / 2 |
| q13 | two_sources, complex | I was denied boarding against my will on flight AF101 of 3 November 2026. What am I owed? | 1 / 2 / 1 | - | 0 / 1 / 2 |
| q14 | two_sources, complex | Flight EK146 of 14 October 2026 arrived in London late. Do UK or EU rules give me compensation? | 0 / 2 / 2 | - | 0 / 1 / 2 |
| q15 | three_sources, complex | What am I owed for flight AF102 of 29 October 2026, taking into account the EU court rulings on delays? | 0 / 1 / 2 | - | 1 / 2 / 1 |
| q16 | error | What was the ticket price of flight BA118 of 4 November 2026? | 1 / 1 / 2 | - | 1 / 2 / 1 |

## Charts

![Quality scores](quality.png)

![Success rate](success.png)

![Time and tokens](cost.png)
