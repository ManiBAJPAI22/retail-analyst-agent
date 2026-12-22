# Eval run 20261221T142957Z_full_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `c35cfb3`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 91.7% | 83.3% | 100.0% | 96.4% | 4.1% | 66.7% | 100.0% | 100.0% | 37.02 | 68.59 | 0/39 |
| reviews | 13 | n/a | n/a | n/a | 70.8% | 18.2% | 76.9% | 100.0% | 100.0% | 33.34 | 44.51 | 0/58 |
| warehouse | 25 | 76.0% | 80.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 14.11 | 36.89 | 0/79 |
| all | 50 | 81.1% | 81.1% | 100.0% | 82.5% | 11.8% | 72.0% | 100.0% | 100.0% | 26.19 | 49.33 | 0/176 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 89.2%, answers 83.8%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.

Reviewer: flagged 12.0% of first answers; 92.0% of final answers passed its checks.
