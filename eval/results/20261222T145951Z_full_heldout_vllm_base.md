# Eval run 20261222T145951Z_full_heldout_vllm_base

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `base` via vllm
- Commit: `e303332-dirty`, questions sha256 `d6fd67540de6`
- Questions: 40 (heldout set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 7 | 85.7% | 85.7% | 100.0% | 100.0% | 4.7% | 71.4% | 100.0% | 100.0% | 6.49 | 7.64 | 0/21 |
| reviews | 8 | n/a | n/a | n/a | 66.2% | 33.8% | 87.5% | 100.0% | 100.0% | 9.72 | 18.95 | 0/40 |
| warehouse | 25 | 92.0% | 80.0% | 96.0% | n/a | n/a | n/a | n/a | 100.0% | 2.45 | 5.05 | 0/84 |
| all | 40 | 90.6% | 81.2% | 96.9% | 82.0% | 20.2% | 80.0% | 100.0% | 100.0% | 3.18 | 10.9 | 0/145 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 93.8%, answers 84.4%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 10.0% of first answers; 90.0% of final answers passed its checks.
