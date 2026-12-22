# Eval run 20261221T135531Z_multi_agent_ollama_qwen2.5-coder-7b

- Agent: multi_agent (planner + SQL analyst + review researcher, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `dc2f04a`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 91.7% | 83.3% | 100.0% | 96.4% | 4.1% | 66.7% | 91.7% | 100.0% | 37.53 | 49.57 | 0/36 |
| reviews | 13 | n/a | n/a | n/a | 70.8% | 18.2% | 76.9% | 100.0% | 100.0% | 33.42 | 44.48 | 0/58 |
| warehouse | 25 | 76.0% | 76.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 14.11 | 20.68 | 0/76 |
| all | 50 | 81.1% | 78.4% | 100.0% | 82.5% | 11.8% | 72.0% | 96.0% | 100.0% | 21.43 | 46.75 | 0/170 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 89.2%, answers 78.4%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.
