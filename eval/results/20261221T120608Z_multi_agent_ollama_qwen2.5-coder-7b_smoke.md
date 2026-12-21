# Eval run 20261221T120608Z_multi_agent_ollama_qwen2.5-coder-7b_smoke

- Agent: multi_agent (planner + SQL analyst + review researcher, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `571bd9b`, questions sha256 `d43c90a1461a`
- Questions: 3

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 1 | 0.0% | 100.0% | 100.0% | n/a | n/a | 100.0% | 0.0% | 100.0% | 16.27 | 16.27 | 0/3 |
| reviews | 1 | n/a | n/a | n/a | 90.0% | 4.2% | 100.0% | 100.0% | 100.0% | 39.84 | 39.84 | 0/3 |
| warehouse | 1 | 100.0% | 100.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 20.29 | 20.29 | 0/3 |
| all | 3 | 50.0% | 100.0% | 100.0% | 90.0% | 4.2% | 100.0% | 50.0% | 100.0% | 20.29 | 39.84 | 0/9 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).
