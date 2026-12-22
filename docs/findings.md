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

## F3. With no reviews to cite, the 7B cited the example ID from its prompt

**Observed once:** 2026-12-21, multi-agent graph (smoke run, commit 571bd9b),
`qwen2.5-coder:7b` via Ollama, question C01.

C01's data part finds the class `musical`, which has no reviews, so the
researcher correctly returned nothing and the answer prompt said "(none found)".
The answer still cited `[ELEC-0123456789ab]`: the format example written in the
answer prompt ("cite the review IDs in square brackets, e.g. [ELEC-0123456789ab]").
The model copied the example as if it were evidence, alongside a made-up
complaint. The same answer also gave a wrong return count (14; the gold is 58).

The citation check in scoring flags it (the ID was never retrieved). The prompt
no longer contains a realistic example ID. The baseline's tool description has
the same example, but no baseline run ever cited it (checked across all runs),
so the baseline prompt is left unchanged to keep its measured results valid.

**Why it matters:** an answer can look well-cited when there is no evidence at
all. This is the reviewer agent's job: reject citations not in the evidence.

## F4. The 7B miscopied a review ID, producing a citation that points nowhere

**Observed once:** 2026-12-21, multi-agent graph (commit dc2f04a),
`qwen2.5-coder:7b` via Ollama, question C04.

The researcher retrieved 10 reviews, including `ELEC-40529f3eee61`. The answer
cited `ELEC-60a29f3eee61`: the same ID with two characters changed. That ID is
not in the corpus at all. The sentence it supports may well paraphrase the real
review, but the citation as written cannot be checked by a reader.

Together with F3 (citing an example ID when no reviews existed), this shows two
different ways the 7B produces citations that are not in the evidence: copying
a prompt example, and miscopying a real ID. The scoring's citation check flags
both. The reviewer agent should reject any cited ID that is not in the
retrieved set; whether to repair a near-match automatically is a separate
question (it would hide the error rate, so any repair should be counted).

## F5. Memory resolved "it" to the previous question's category, not the previous answer's class

**Observed once:** 2026-12-21, conversation memory (commit 6ff0e8a),
`qwen2.5-coder:7b` via Ollama, conversation M05.

Turn 1: "Which Electronics class had the most store return records in 2002?"
The answer correctly named `musical`. Turn 2: "How many return records did it
have in 2001?" The rewriter produced "How many return records did the
Electronics class have in 2001?": it took the referent from the previous
*question* ("Electronics") instead of the previous *answer* ("musical"). The
rest of the turn then failed.

Across the 9 follow-ups in eval/conversations.jsonl, 8 rewrites matched the
intended meaning; this was the only miss, and the only follow-up whose
referent appears only in an answer. Not fixed yet: one example is not enough
to tune against. Worth testing: putting the previous result's key values
(not just the answer text) into the rewriter's context.

## F6. The 7B retyped a long item ID with one character doubled

**Observed:** 2026-12-21, full agent (commit c35cfb3), `qwen2.5-coder:7b` via
Ollama, question W24.

The query was right and its result listed five item IDs such as
`AAAAAAAAGDFAAAAA`. The answer wrote the third as `AAAAAAAAAGDFAAAAA`, with one
`A` too many. The reviewer flagged the label as missing, and the one rewrite
it allows repeated the mistake. Same weakness as F4 (a miscopied review ID):
long, repetitive identifiers are hard for a small model to copy exactly.

Fix: before the review, a token of 10 or more letters and digits that is not
a result value but is one edit away from exactly one result value is
replaced with that value, and the repair is recorded in the trace
(`label_repairs`). Tokens near two values, or further away, are left for the
reviewer to flag.

## F7. The 7B corrected a typo in a data value, so the answer no longer matched it

**Observed:** 2026-12-22, full agent (commit `b004e96`), held-out question H24.

TPC-DS spells one return reason "Not the product that was ordred". The
query returned that value correctly; the answer quoted it as "Not the
product that was ordered". A reader would not mind, but any exact match on
the value (the scorer's, or a downstream join on the text) fails. The
reviewer's label check did not catch it either. Generated text should not
be trusted to reproduce data values verbatim, even when asked to.

## F8. The 7B reported a percentage as if it were a fraction

**Observed:** 2026-12-22, full agent (commit `b004e96`), held-out question H19.

The query computed the percentage change in catalog revenue directly
(`... * 100`) and returned 0.8949. The answer said revenue "increased by
89.49%": the model treated the already-scaled value as a fraction and
multiplied by 100 again. The reviewer flagged the unsupported number; its
one rewrite repeated it. Not fixed: found on the held-out set, which is not
used for tuning. A fix to test on the dev set: name the unit in the result
column (`pct_change`) and tell the answer step that columns named `pct`
are already percentages.

## F9. After fine-tuning, the 7B bound columns to the wrong table alias on new databases

**Observed:** 2026-12-22, LoRA adapter `sql-lora` (1 epoch), BIRD mini-dev
sample, served by vLLM.

The base model wrote BIRD queries with descriptive aliases (`frpm f`,
`schools s`). After fine-tuning on BIRD train, whose gold SQL uses `T1`,
`T2`, it switched to that style, and often attached a column to the wrong
one: `T2.District` for a column of `T1`, `T2.hero_id` for a column of the
other table. Opaque aliases remove the cue that tells the model which
table a column belongs to. Of 150 questions, correct answers fell from 12
to 3 with the SQL error rate unchanged. Test next: rewrite the training
SQL with table-name aliases before training.

## F10. Answers that deny the data the query returned, and a scorer that credited them

**Observed:** 2026-12-23, the live demo (base 7B writing the answer, fine-tuned
7B writing the SQL, on vLLM), and in four earlier conversation runs (M05.1).

Asked "Which Electronics class had the most store return records in 2002?",
the SQL was right (musical, 58) but the answer read "Electronics" as a class:
"The Electronics class had no store return records in 2002 ... the musical
class had 58 returns, which indicates that the Electronics class had none."
The reviewer passed it (58 is in the result), and the scorer counted the four
earlier occurrences as correct, because it only checks that "musical" appears.

Fix: the reviewer now flags a sentence that says there was nothing ("had no
... records", "none", "zero") when the query returned a label or a non-zero
number, unless the sentence is about reviews ("there is no review evidence"
is a legitimate answer). Over all 644 earlier answers with a result, it
flags 4, all this mistake, and no correct answer. The scorer is unchanged,
so the conversation runs' M05.1 credit stands as recorded; it is overstated.

Follow-up the same day: the rewrite feedback now states what the result
says, and if the rewrite still contradicts the result (denies it, or leaves
out its labels), the prose is replaced by a sentence built from the result
itself, keeping only sentences that report reviews. Full agent on vLLM, SQL
analyst fine-tuned: answers 91.9% -> 94.6% (dev), 87.5% -> 96.9% (held-out),
SQL unchanged; five answers were built from the result (W24, H10, H12, H23,
H24), all correct, and no answer went from right to wrong. The live demo
still answered the original question wrongly twice before this change; with
it, the same answer is built from the result.

## F11. Showing the answer writer the query: fixes one misreading, adds another

**Observed:** 2026-12-23, full agent on vLLM (base 7B answers, fine-tuned 7B
SQL), commit `67952ee`.

The answer writer was given the question and the result rows but not the
query, so it could not see that "musical" was an Electronics class (F10).
With the query added to its prompt, it answered the demo question correctly
on its first draft. Across both question sets the effect was a wash: dev
answers 94.6% -> 97.3% (C08 fixed), held-out 96.9% -> 93.8% (H18 broken),
first drafts flagged 2 -> 2 and 5 -> 5. H18 asked which quarter of 2002 had
the most web revenue; the result said 4, and the answer said "the first
quarter (Q1)", most likely reading the query's `LIMIT 1`. The reviewer
missed it: its label check covered text values only, and quarter 1 is an
exempt small number. The base 7B code model is the weak link for writing
prose; each piece of context fixes one misreading and can cause another.

Refined the same day (`cbacbfe`): the answer writer now sees the query with
its final ORDER BY and LIMIT left out, and the reviewer checks that a small
result's quarter or month is stated. Dev answers 97.3%, held-out 96.9% (SQL
unchanged); both the demo question and H18 are now answered correctly on the
first draft, without the fallback. The remaining fallbacks (1 dev, 5
held-out) are labels copied inexactly: long item IDs, the data's own typo
"ordred" and truncated name "Conventional childr", a plural. The fallback
writes those from the result, so the answers stay correct.
