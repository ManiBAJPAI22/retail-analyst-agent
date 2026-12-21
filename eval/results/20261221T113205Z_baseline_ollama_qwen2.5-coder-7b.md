# Eval run 20261221T113205Z_baseline_ollama_qwen2.5-coder-7b

- Agent: baseline (single agent, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `3b3d56f`, questions sha256 `d43c90a1461a`
- Questions: 50

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 0.0% | 0.0% | 8.3% | 32.7% | 0.5% | 33.3% | 100.0% | 100.0% | 21.93 | 50.95 | 19/29 |
| reviews | 13 | n/a | n/a | n/a | 26.9% | 4.5% | 7.7% | 100.0% | 100.0% | 12.53 | 33.77 | 13/26 |
| warehouse | 25 | 20.0% | 20.0% | 28.0% | n/a | n/a | n/a | n/a | 100.0% | 19.44 | 107.33 | 54/64 |
| all | 50 | 13.5% | 13.5% | 21.6% | 29.6% | 2.7% | 20.0% | 100.0% | 100.0% | 14.58 | 104.29 | 86/119 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).
