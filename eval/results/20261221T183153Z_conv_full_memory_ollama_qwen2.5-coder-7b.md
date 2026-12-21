# Conversation run 20261221T183153Z_conv_full_memory_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer); conversation memory: on
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `ee06a04`, conversations sha256 `e25e1c67a81f`
- 8 conversations, 17 turns

| Turns | n | SQL exec acc. | Answer acc. | P@10 | Cited | Citations valid |
|---|---|---|---|---|---|---|
| opening | 8 | 71.4% | 85.7% | 95.0% | 100.0% | 100.0% |
| follow-up | 9 | 75.0% | 75.0% | 100.0% | 100.0% | 100.0% |
| all | 17 | 73.3% | 80.0% | 97.5% | 100.0% | 100.0% |

Follow-ups rewritten: 9; rewrites rejected: 0; follow-ups passed through unchanged: 0.
Each turn is scored against what it means in context (eval/build_conversations.py).
