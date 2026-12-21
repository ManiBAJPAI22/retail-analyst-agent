# Findings

Observations made while building and evaluating the system, recorded with
enough detail to reproduce them. Numbers here come from this project's own runs.

## F1. Qwen2.5-Coder-7B under Ollama returns tool calls as plain text

**Observed:** 2026-12-21, Ollama 0.40.25, model `qwen2.5-coder:7b`
(digest `dae161e27b0e`), OpenAI-compatible endpoint `/v1/chat/completions`,
temperature 0.

Given one tool (`run_sql`) and the request "How many rows are in the
store_returns table? Use the tool.", the model chose the right tool and wrote
correct SQL, but returned it as message *text*:

```
finish_reason = "stop"
tool_calls    = []
content       = {"name": "run_sql", "arguments": {"sql": "SELECT COUNT(*) FROM store_returns"}}
```

An agent loop that only reads the structured `tool_calls` field would treat this
as a final answer and never run the query.

**Likely cause:** the chat template Ollama ships for this model does not map the
model's tool-call output back into structured tool calls. The model's intent is
correct; the serving layer drops the structure.

**How the project handles it:** the LLM client (`src/analyst/llm/client.py`)
recovers a call from the text when the text parses as a call to one of the
tools that were offered, and marks it `recovered=True`. Every recovered call is
counted, so evaluation reports can show how often each model needed it.

**To study later:**

- How often it happens per model on the evaluation set (recovered / total calls).
- Whether serving the same weights with vLLM and a tool-call parser (week 3)
  removes it, which would separate a serving issue from a model issue.
- Whether other 7-8B models under Ollama (for example `qwen2.5:7b`,
  `qwen3:8b`) show the same behaviour.

**Reproduce:**

```bash
ollama pull qwen2.5-coder:7b
uv run python - <<'PY'
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
tools = [{"type": "function", "function": {"name": "run_sql",
  "description": "Run a read-only SQL query.",
  "parameters": {"type": "object", "properties": {"sql": {"type": "string"}},
                 "required": ["sql"]}}}]
r = c.chat.completions.create(model="qwen2.5-coder:7b", temperature=0, tools=tools,
  messages=[{"role": "user", "content": "How many rows are in store_returns? Use the tool."}])
print(r.choices[0].message.tool_calls, r.choices[0].message.content)
PY
```

## F2. The local 7B baseline answered a combined question without querying the warehouse

**Observed once (not yet a measured rate):** 2026-12-21, baseline agent,
`qwen2.5-coder:7b` via Ollama, temperature 0.

Question: "Which Electronics item class had the most store returns in 2002, and
what do customers complain about for that class?"

The model made one tool call, a review search filtered to class `audio`, and
then answered. It never ran SQL, so "audio" was assumed rather than found; the
answer described complaints "in 2002" using reviews from any year; and it cited
no review IDs although the prompt asks for them. The search call itself was
written as text and recovered (F1). Two model calls, 20.7 s wall time.

The answer reads fluently but its premise is unsupported. This is the failure
the reviewer agent (week 2) is meant to catch: numbers must come from a query
result, quotes from a retrieved review.

**To measure:** on the evaluation set, the share of warehouse and combined
questions answered with no successful SQL, and the share of review claims with
no citation, for each model and for the baseline versus the full system.
