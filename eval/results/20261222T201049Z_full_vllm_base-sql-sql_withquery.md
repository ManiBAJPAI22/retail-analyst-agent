# Eval run 20261222T201049Z_full_vllm_base-sql-sql_withquery

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `base` via vllm; SQL analyst: `sql`
- Commit: `67952ee`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 100.0% | 100.0% | 100.0% | 89.1% | 4.2% | 66.7% | 100.0% | 100.0% | 5.24 | 5.93 | 0/36 |
| reviews | 13 | n/a | n/a | n/a | 69.2% | 18.2% | 100.0% | 100.0% | 100.0% | 7.62 | 9.53 | 0/64 |
| warehouse | 25 | 92.0% | 96.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 2.51 | 4.98 | 0/76 |
| all | 50 | 94.6% | 97.3% | 100.0% | 78.3% | 11.8% | 84.0% | 100.0% | 100.0% | 4.05 | 9.36 | 0/176 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 97.3%, answers 97.3%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 4.0% of first answers; 96.0% of final answers passed its checks.
