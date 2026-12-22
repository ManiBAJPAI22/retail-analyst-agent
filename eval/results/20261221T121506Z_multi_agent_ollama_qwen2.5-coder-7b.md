# Eval run 20261221T121506Z_multi_agent_ollama_qwen2.5-coder-7b

- Agent: multi_agent (planner + SQL analyst + review researcher, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `3899368-dirty`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 16.7% | 33.3% | 100.0% | 96.4% | 4.1% | 50.0% | 100.0% | 100.0% | 29.75 | 39.05 | 0/38 |
| reviews | 13 | n/a | n/a | n/a | 70.8% | 18.2% | 76.9% | 100.0% | 100.0% | 32.01 | 42.9 | 0/58 |
| warehouse | 25 | 76.0% | 76.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 14.12 | 20.48 | 0/76 |
| all | 50 | 56.8% | 62.2% | 100.0% | 82.5% | 11.8% | 64.0% | 100.0% | 100.0% | 19.92 | 38.79 | 0/172 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 70.3%, answers 62.2%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.
