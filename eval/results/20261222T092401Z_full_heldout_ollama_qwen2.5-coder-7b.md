# Eval run 20261222T092401Z_full_heldout_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `b004e96`, questions sha256 `d6fd67540de6`
- Questions: 40 (heldout set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 7 | 85.7% | 85.7% | 100.0% | 100.0% | 4.7% | 57.1% | 100.0% | 100.0% | 39.75 | 47.26 | 0/21 |
| reviews | 8 | n/a | n/a | n/a | 67.5% | 34.5% | 75.0% | 100.0% | 100.0% | 53.35 | 97.05 | 0/36 |
| warehouse | 25 | 80.0% | 80.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 20.69 | 28.29 | 0/78 |
| all | 40 | 81.2% | 81.2% | 100.0% | 82.7% | 20.6% | 66.7% | 100.0% | 100.0% | 24.5 | 80.17 | 0/135 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 90.6%, answers 87.5%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 15.0% of first answers; 85.0% of final answers passed its checks.
