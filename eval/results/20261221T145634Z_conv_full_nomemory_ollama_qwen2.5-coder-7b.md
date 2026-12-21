# Conversation run 20261221T145634Z_conv_full_nomemory_ollama_qwen2.5-coder-7b

- Agent: full (planner + SQL analyst + review researcher + reviewer); conversation memory: off
- Model: `qwen2.5-coder:7b` via ollama
- Commit: `6ff0e8a`, conversations sha256 `e25e1c67a81f`
- 8 conversations, 17 turns

| Turns | n | SQL exec acc. | Answer acc. | P@10 | Cited | Citations valid |
|---|---|---|---|---|---|---|
| opening | 8 | 85.7% | 85.7% | 95.0% | 100.0% | 100.0% |
| follow-up | 9 | 0.0% | 0.0% | 65.0% | 50.0% | 100.0% |
| all | 17 | 40.0% | 40.0% | 80.0% | 75.0% | 100.0% |

Follow-ups rewritten: 0; rewrites rejected: 0; follow-ups passed through unchanged: 9.
Each turn is scored against what it means in context (eval/build_conversations.py).
