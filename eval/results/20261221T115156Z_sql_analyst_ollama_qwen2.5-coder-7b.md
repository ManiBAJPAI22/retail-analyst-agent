# Eval run 20261221T115156Z_sql_analyst_ollama_qwen2.5-coder-7b

- Agent: sql_analyst (schema retrieval + error retries, warehouse only)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `9d59b7c-dirty`, questions sha256 `d43c90a1461a`
- Questions: 25

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warehouse | 25 | 76.0% | 64.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 11.13 | 17.06 | 0/50 |
| all | 25 | 76.0% | 64.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 11.13 | 17.06 | 0/50 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).
