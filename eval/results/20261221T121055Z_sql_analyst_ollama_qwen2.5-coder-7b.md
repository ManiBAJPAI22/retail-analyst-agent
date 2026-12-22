# Eval run 20261221T121055Z_sql_analyst_ollama_qwen2.5-coder-7b

- Agent: sql_analyst (schema retrieval + error retries, warehouse only)
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `2aa82ed`, questions sha256 `44f381f12dca`
- Questions: 25 (dev set)

| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | Citations valid | Completed | p50 s | p95 s | Recovered calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warehouse | 25 | 76.0% | 72.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 10.6 | 16.76 | 0/51 |
| all | 25 | 76.0% | 72.0% | 100.0% | n/a | n/a | n/a | n/a | 100.0% | 10.6 | 16.76 | 0/51 |

Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules
(`eval/build_questions.py`), so retrieval scores against them are a lower bound.
Latency is model time plus tool time per question (rate-limit waits excluded).

Lenient scores (all questions): SQL 88.0%, answers 76.0%. These accept a result without its supporting columns, plural labels, and one-character typos in multi-word labels; the strict scores above are the headline numbers.
