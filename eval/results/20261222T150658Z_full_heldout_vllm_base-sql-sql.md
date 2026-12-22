# Eval run 20261222T150658Z_full_heldout_vllm_base-sql-sql

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `base` via vllm; SQL analyst: `sql`
- Commit: `e303332-dirty`, questions sha256 `d6fd67540de6`
- Questions: 40 (heldout set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 4.7% | 85.7% | 100.0% | 100.0% | 8.56 | 10.7 | 0/21 |
| reviews | 8 | n/a | n/a | n/a | 66.2% | 33.8% | 87.5% | 100.0% | 100.0% | 11.3 | 20.5 | 0/40 |
| warehouse | 25 | 100.0% | 84.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 2.43 | 4.18 | 0/80 |
| all | 40 | 100.0% | 87.5% | 100.0% | 82.0% | 20.2% | 86.7% | 100.0% | 100.0% | 3.27 | 11.6 | 0/141 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 100.0%, answers 90.6%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 12.5% of first answers; 90.0% of final answers passed its checks.
