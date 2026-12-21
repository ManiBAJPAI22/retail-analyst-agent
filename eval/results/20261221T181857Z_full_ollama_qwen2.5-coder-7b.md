# Eval run 20261221T181857Z_full_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `ee06a04`, questions sha256 `44f381f12dca`
- Questions: 50

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 75.0% | 91.7% | 100.0% | 96.4% | 4.1% | 58.3% | 100.0% | 100.0% | 38.8 | 68.59 | 0/38 |
| reviews | 13 | n/a | n/a | n/a | 70.8% | 18.2% | 76.9% | 100.0% | 100.0% | 34.83 | 60.32 | 0/58 |
| warehouse | 25 | 84.0% | 88.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 18.74 | 44.81 | 0/78 |
| all | 50 | 81.1% | 89.2% | 100.0% | 82.5% | 11.8% | 68.0% | 100.0% | 100.0% | 24.56 | 60.17 | 0/174 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Reviewer: flagged 8.0% of first answers; 96.0% of final answers passed its checks.
