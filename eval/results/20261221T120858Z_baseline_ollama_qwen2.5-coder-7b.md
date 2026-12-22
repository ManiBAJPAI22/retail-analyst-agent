# Eval run 20261221T120858Z_baseline_ollama_qwen2.5-coder-7b

- Agent: baseline (single agent, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `2aa82ed`, questions sha256 `44f381f12dca`
- Questions: 50 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 12 | 0.0% | 0.0% | 8.3% | 32.7% | 0.5% | 33.3% | 100.0% | 100.0% | 15.06 | 25.15 | 19/29 |
| reviews | 13 | n/a | n/a | n/a | 26.9% | 4.5% | 7.7% | 100.0% | 100.0% | 12.6 | 32.43 | 13/26 |
| warehouse | 25 | 20.0% | 20.0% | 32.0% | n/a | n/a | n/a | n/a | 100.0% | 18.52 | 107.33 | 46/62 |
| all | 50 | 13.5% | 13.5% | 24.3% | 29.6% | 2.7% | 20.0% | 100.0% | 100.0% | 13.52 | 104.29 | 78/117 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 13.5%, answers 13.5%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.
