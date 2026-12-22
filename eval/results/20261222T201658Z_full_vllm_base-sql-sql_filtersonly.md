# Eval run 20261222T201658Z_full_vllm_base-sql-sql_filtersonly

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `base` via vllm; SQL analyst: `sql`
- Commit: `cbacbfe`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 100.0% | 100.0% | 100.0% | 89.1% | 4.2% | 66.7% | 100.0% | 100.0% | 6.25 | 6.64 | 0/36 |
| reviews | 13 | n/a | n/a | n/a | 69.2% | 18.2% | 100.0% | 100.0% | 100.0% | 8.59 | 10.1 | 0/64 |
| warehouse | 25 | 92.0% | 96.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 2.41 | 5.01 | 0/76 |
| all | 50 | 94.6% | 97.3% | 100.0% | 78.3% | 11.8% | 84.0% | 100.0% | 100.0% | 5.06 | 9.83 | 0/176 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 97.3%, answers 97.3%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 4.0% of first answers; 98.0% of final answers passed its checks.
