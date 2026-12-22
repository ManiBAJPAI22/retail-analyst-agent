# Eval run 20261222T194732Z_full_heldout_vllm_base-sql-sql_fallback

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `base` via vllm; SQL analyst: `sql`
- Commit: `48b17a2`, questions sha256 `d6fd67540de6`
- Questions: 40 (heldout set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 4.7% | 85.7% | 100.0% | 100.0% | 6.18 | 8.38 | 0/21 |
| reviews | 8 | n/a | n/a | n/a | 66.2% | 33.8% | 87.5% | 100.0% | 100.0% | 9.15 | 12.77 | 0/40 |
| warehouse | 25 | 100.0% | 96.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 2.43 | 4.21 | 0/80 |
| all | 40 | 100.0% | 96.9% | 100.0% | 82.0% | 20.2% | 86.7% | 100.0% | 100.0% | 3.33 | 9.77 | 0/141 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 100.0%, answers 96.9%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 12.5% of first answers; 87.5% of final answers passed its checks.
