# Conversation run 20261221T184225Z_conv_full_memory_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer); conversation memory: on
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `24eb315-dirty`, conversations sha256 `e25e1c67a81f`
- 8 conversations, 17 turns

| Turns | n | SQL exec acc. | Answer acc. | P@10 | Cited | Citations valid |
|---|---|---|---|---|---|---|
| opening | 8 | 85.7% | 85.7% | 95.0% | 100.0% | 100.0% |
| follow-up | 9 | 87.5% | 87.5% | 100.0% | 100.0% | 100.0% |
| all | 17 | 86.7% | 86.7% | 97.5% | 100.0% | 100.0% |

Follow-ups rewritten: 9; rewrites rejected: 0; follow-ups passed through unchanged: 0.
Each turn is scored against what it means in context (eval/build_conversations.py).
