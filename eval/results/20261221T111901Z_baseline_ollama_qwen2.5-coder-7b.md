# Eval run 20261221T111901Z_baseline_ollama_qwen2.5-coder-7b

- Agent: baseline (single agent, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `4d4a2ba`, questions sha256 `0c5d13f8c60a`
- Questions: 50

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 8.3% | 8.3% | 16.7% | 32.7% | 0.5% | 25.0% | 100.0% | 100.0% | 15.23 | 21.4 | 21/29 |
| reviews | 13 | n/a | n/a | n/a | 26.9% | 4.5% | 7.7% | 100.0% | 100.0% | 11.66 | 32.25 | 13/26 |
| warehouse | 25 | 8.0% | 16.0% | 24.0% | n/a | n/a | n/a | n/a | 100.0% | 18.23 | 104.29 | 61/67 |
| all | 50 | 8.1% | 13.5% | 21.6% | 29.6% | 2.7% | 16.0% | 100.0% | 100.0% | 13.37 | 94.83 | 95/122 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).
