# Eval run 20261222T090641Z_baseline_heldout_ollama_qwen2.5-coder-7b

- Agent: baseline (single agent, no reviewer)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `4ac383c`, questions sha256 `d6fd67540de6`
- Questions: 40 (heldout set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 7 | 0.0% | 14.3% | 14.3% | 28.6% | 0.4% | 14.3% | 100.0% | 100.0% | 19.64 | 35.48 | 12/17 |
| reviews | 8 | n/a | n/a | n/a | 20.0% | 2.4% | 12.5% | 100.0% | 100.0% | 14.32 | 35.37 | 7/15 |
| warehouse | 25 | 20.0% | 28.0% | 60.0% | n/a | n/a | n/a | n/a | 100.0% | 18.43 | 81.65 | 38/62 |
| all | 40 | 15.6% | 25.0% | 50.0% | 24.0% | 1.5% | 13.3% | 100.0% | 100.0% | 18.08 | 81.65 | 57/94 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 21.9%, answers 25.0%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.
