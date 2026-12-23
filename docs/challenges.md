# Challenges

Problems met while building this project, what caused them and what was done.
Model behaviour worth studying in its own right is in [findings.md](findings.md);
this log covers everything else as well. Numbers come from this project's own
runs and logs.

## Environment and data

### C1. Python 3.14 was too new for the ML stack

The system Python was 3.14; PyTorch (needed by sentence-transformers) had no
wheels for it. The project pins Python 3.12 through `uv`.

### C2. The reviews dataset could not be loaded the standard way

Amazon Reviews 2023 on the Hugging Face Hub ships a loading script, and
`datasets` 5.x no longer runs loading scripts. The loader reads the raw JSONL
files instead, at a pinned revision, with seeded byte-range sampling through
`HfFileSystem`, stratified across each file so the sample is not just its
first megabytes.

### C3. Exact duplicate reviews

About 1.7% of sampled reviews were exact duplicates in the source, so review
IDs (content hashes) collided and slices came up short. Each slice now draws a
25% reserve and fills from it.

### C4. An 11.8 GB metadata file

Home_and_Kitchen product metadata is a single 11.8 GB JSONL file with no
Parquet copy. It is read with a parallel range scan that searches for
`"parent_asin": "` and keeps only products that have sampled reviews; a line
belongs to the range in which it starts, so none is read twice or skipped.

### C5. Containers not reachable from the host

On this machine the Docker Compose plugin pointed at a missing binary, and
Colima's port forwarding did not work for any container. Rather than restart
Colima (which would stop another running cluster), Qdrant runs in embedded
mode (`QDRANT_PATH`). Costs of that choice:

* one process at a time can open the store, so the demo API and the evaluation
  runner cannot run together, and the retrieval test fails while the API runs;
* Qdrant warns that embedded mode is not meant for more than 20,000 points
  (the index has 100,000). Search still works at this size.

### C6. Qdrant client and server versions

The client library was newer than the pinned server image and reported the
version mismatch. The server is pinned to 1.20.1 to match.

### C7. DuckDB quirks

Opening the same database file twice in one process with different settings
fails, so the agents share one read-only `SqlRunner`. DuckDB 2.x also removed
APIs older examples rely on (`fetch_arrow_table`, `fetchone` on relations).

## Models

### C8. The local model's tool calls arrive as text

Under Ollama, `qwen2.5-coder:7b` often writes its tool calls into the message
text instead of the tool-call field (finding F1): 86 of the baseline's 119
calls had to be recovered from text. The later agents ask for SQL in a code
block instead of using tool calling, which avoids the problem.

### C9. Free hosted model quota

Groq's free tier allows 100 requests a day and 8,000 tokens a minute
(measured from response headers). A 50-question baseline run needs more than
a day's requests. The client honours `Retry-After`, treats a long advised
wait as the daily cap, and stops the run cleanly so it resumes from the cache
the next day. Status: 23 of 50 questions done.

### C10. Latency of a local 7B model

A combined question (figures plus reviews) takes 3 or more model calls; in the
demo on 2026-12-21 two such questions took 89 s and 55 s of model and tool
time on this laptop. Responses are cached, so repeated questions return
quickly; first answers do not.

## Evaluation and accuracy

### C11. Wrong joins give wrong numbers that nothing flags

The demo's first question, "Which Electronics class had the most store
returns in 2002?", was answered "dvd/vcr players, with 110,660 returns". The
query joined `item` on `sr_item_sk = ss_item_sk`, a condition with no item
column in it, so every return was paired with every item. The reviewer passed
the answer, correctly: 110,660 was in the query result. It checks the answer
against the result, not the result itself.

Across the last full run and the conversation run, 4 of the 17 wrong queries
had this kind of mistake: a returns table joined to its sales table on the
ticket or order number only, which counts each return once per line of its
ticket, or a join that pairs every row with every row.

Fix (`src/analyst/tools/sql_check.py`): before a query runs, its joins are
checked using DuckDB's own parser, so each join is judged with the tables
actually on its two sides. A query with either mistake is not run; the
problem is sent back to the model as feedback. Measured on the model's own
SQL from three earlier runs: it flags 0 of 72 correct queries and 4 of 17
wrong ones (all of the join cases), and none of the 37 gold queries. The
schema hint for return tables was also reworded: it used to say only how a
return "links to its sale", which invited the join.

Result (full run at `ee06a04`): the three join failures among the 50
questions and the conversation follow-ups (W05, W09, M08.2) were all fixed,
and answer accuracy rose from 81.1% to 89.2%. But the join check never
fired: with the reworded hint the model joined sales on both keys, or not at
all. The hint did the work; the check remains as a guard (it catches the
demo's query) whose effect on these questions was zero.

After reverting an unrelated rule that backfired (C14), the run at `24eb315`
against the run before these changes (`c35cfb3`): SQL accuracy 81.1% to
86.5%, answer accuracy 81.1% to 86.5% (50 questions); conversation
follow-ups 75% to 87.5% (9 follow-ups). Changed questions: W05, W09, W24 and
M08.2, all from failing to passing; none from passing to failing.

### C12. Tuning against the questions used to measure

The glossary, and the fixes in C11 and later, were made by looking at
failures on the same 50 questions used to report accuracy. Gains measured
on those questions overstate how well the fixes generalise. The planned
question set expansion includes questions written without looking at the
glossary or these failures, to measure that.

### C13. Measuring correctly

Several scoring and harness bugs had to be found and fixed before the numbers
could be trusted:

* a 0.5% numeric tolerance let 5,579 match a gold value of 5,578 (now 1e-6
  relative, 0.01 absolute);
* `Decimal` values were compared as text, so 144685.70 did not equal 144685.7;
* ties at a top-N cut-off made gold answers depend on row order (ranking
  queries now break ties, and order is not checked within a tie);
* the commit was recorded at the end of a run, and untracked files marked
  runs dirty (now recorded at the start, ignoring untracked files);
* latency included rate-limit waits on live runs and almost nothing on cache
  replays (now model time plus tool time, the same either way);
* quota errors were scored as model failures (now the run stops instead).

### C14. A one-sentence prompt rule missed its target and moved other queries

Three failures ranked "top reasons for returns" by summed return amount
instead of by number of return records (W18, C06, M07.2). A glossary
sentence was added: rank by returns by counting records, sum amounts only
when an amount is asked for. In the next run all three still summed amounts,
and three questions that were right before (C01, C12, M05.1) changed shape:
`SELECT i_class ... ORDER BY COUNT(*) DESC LIMIT 1`, the right class but no
count column, which the strict scorer marks wrong. The rule was reverted
(`24eb315`).

Lesson for the 7B: a rule in the prompt is not a fix until a run shows it
changed the targeted queries and nothing else. Every prompt change re-rolls
every query that sees it.

### C15. A crash only the held-out set could find

The first full-agent run on the held-out set stopped at question 25 of 40.
"How many web sales line items of Women's products..." made value linking
match the warehouse class `womens`, from a category with no reviews; the
planner looked that class up in its map of review classes and raised
`KeyError`, and the exception ended the whole run. No dev question names a
class outside Electronics and Home, so the dev set could not have caught it.

Fixes (`8ef5b5c`): the planner ignores linked classes it has no reviews for
(with a regression test that fails on the old code), and the eval runner now
scores a question whose agent raises as a failed answer and carries on, so
one crash no longer discards a run. The held-out run was then repeated in
full.

### C16. How much of the dev-set accuracy carries over

Held-out set: 40 questions written after the dev failures were studied and
committed before any agent ran on them (`4ac383c`). Local 7B, same models:

| | Dev SQL | Dev answer | Held-out SQL | Held-out answer |
|---|---|---|---|---|
| Baseline (single agent) | 13.5% | 13.5% | 15.6% | 25.0% |
| Full system | 86.5% | 86.5% | 81.2% | 81.2% |

The full system loses about 5 points on unseen questions; its lead over the
baseline holds (65.6 points SQL, 56.2 points answers). Retrieval held too:
P@10 82.5% dev, 82.7% held-out; citations 100% valid on both.

The 8 held-out failures split into model mistakes and strict scoring.
Model mistakes: order lines counted instead of distinct orders (H05);
single sale lines ranked instead of totals per item (H12); a percentage
read as a fraction and multiplied by 100 again (H19, finding F8); "value of
returns" read as the amount including tax (H38, arguably a definition
question). Strict scoring: the right label returned without its count
column (H14, H21, H24), a class named in the plural (H23: "newborns" for
`newborn`), and a typo in the data silently corrected in the answer (H24,
finding F7). Per the held-out rule none of these was used to change the
agents.

### C17. Tested locally, broken in CI

The demo's API tests import FastAPI, an optional extra. Locally both extras
were installed, so every test passed; CI installs only the core
dependencies, and the first push with the demo failed at test collection.
CI now installs the `api` and `ui` extras, and the fix was checked by
running the CI steps in a fresh environment with only the declared
dependencies before pushing.

### C18. Strict scoring hides answers that are right

Strict SQL accuracy needs every gold column, so a ranking query that
returns the right class without its count fails; strict answer matching
fails "newborns" for `newborn` and a corrected typo in the data. Across
the dev and held-out runs of the full system, 7 right answers failed this
way. Changing the headline metric after seeing results would make the
numbers incomparable, so the strict scores stay the headline and a lenient
score is reported beside them (definitions in `eval/scoring.py`; single-word
labels such as item IDs get no tolerance). Rescoring every run left all
strict scores unchanged:

| Run | Strict SQL | Strict answers | Lenient SQL | Lenient answers |
|---|---|---|---|---|
| Baseline, dev | 13.5% | 13.5% | 13.5% | 13.5% |
| Full system, dev | 86.5% | 86.5% | 91.9% | 89.2% |
| Baseline, held-out | 15.6% | 25.0% | 21.9% | 25.0% |
| Full system, held-out | 81.2% | 81.2% | 90.6% | 87.5% |

### C19. A validation loss that measures nothing

The LoRA run ended with validation loss 0.00006 and 100% token accuracy.
The validation pairs are TPC-DS template questions with different values
than the training pairs, so the model only had to learn the templates; the
number says nothing about new questions. Generalisation is measured instead
on the separately written held-out questions and on BIRD databases the
model never saw (C20).

### C20. Fine-tuning helped on our warehouse and hurt on unseen databases

LoRA on Qwen2.5-Coder-7B-Instruct, 1 epoch on 13,259 examples (4,515
TPC-DS, 8,954 BIRD train), 55.7 minutes on one H100 on Modal, about $4.
Measured with vLLM 0.35 on the same GPU, one query per question, no
retries:

| Model | TPC-DS (69) | of which held-out (32) | BIRD mini-dev sample (150) |
|---|---|---|---|
| Base 7B | 68.1% | 71.9% | 8.0% |
| Fine-tuned 7B | 75.4% | 84.4% | 2.0% |

The TPC-DS gain holds on the held-out questions, which were written apart
from the training templates (though after their failures were seen; see
the caveat in training/build_sql_dataset.py). On BIRD the fine-tuned model
writes BIRD-train's style (T1/T2 aliases, INNER JOIN) but often binds a
column to the wrong alias: correct answers fell from 12 to 3 while SQL
errors stayed level (38 and 37). Possible causes, not yet tested: noisy
gold SQL in BIRD train, and conventions that differ from the 2025 revision
of mini-dev used for testing. The plan's rule applies: publish the result,
and route unfamiliar databases to a model that does better there.

Also: the script that stopped the vLLM server after measuring printed
"server stopped", but `modal app stop` had asked for confirmation that a
script cannot give, and the GPU kept running until it was stopped by hand
a few minutes later. The command now passes `--yes`, and the app list is
checked after stopping.

### C21. The fine-tuned model in the agent

The full agent with every role on the base model, then with only the SQL
analyst switched to the fine-tuned adapter, both on vLLM on one H100
(2026-12-22):

| Full agent | Dev SQL | Dev answers | Held-out SQL | Held-out answers |
|---|---|---|---|---|
| All roles base 7B | 86.5% | 78.4% | 90.6% | 81.2% |
| SQL analyst fine-tuned | 94.6% | 91.9% | 100.0% | 87.5% |

The fine-tuned SQL model lifts the whole system on both question sets.
Two caveats travel with these numbers: the held-out set is not fully blind
for this model (the training measures were chosen after its failures were
seen), and on BIRD the same adapter does worse than the base model (C20).
With all roles on vLLM the agent answers in 3 to 6 seconds at the median,
against about 25 seconds with the 4-bit model on the laptop. Answer
accuracy with every role on the 16-bit base model (78.4% on dev) is below
the 4-bit laptop run (86.5%) at the same SQL accuracy; why is not yet
examined.

### C22. Making a model evaluation replay exactly in CI

CI cannot run the model, so it replays recorded responses: a response is
found by hashing the exact request, and any change in a prompt means a
miss. The warehouse is regenerated in CI (DuckDB's TPC-DS generator is
deterministic; all 25 dev warehouse gold answers reproduce, in 2.2
seconds). Getting every prompt byte-identical on GitHub's runner took three
fixes, each found by CI itself:

* `astral-sh/setup-uv` has no floating major tag (`@v10` does not resolve);
  it is pinned to the v10.4.2 commit.
* Row order. The answer prompt contains the query's rows, and a query that
  leaves order open returned them differently with a different number of
  threads. Recording and replay now run DuckDB on one thread.
* Ties at a LIMIT. Two questions' model queries cut through tied rows (W17:
  three reasons tied at 199; H12: single sale lines tied at the maximum
  quantity), so which rows return differs between machines even on one
  thread. Both are left out, with the reason in `eval/ci_eval.py`.

Embeddings agreed across platforms: no question missed because schema
retrieval ranked tables differently on Linux. The CI evaluation now replays
98 responses for 48 questions with no model or network calls, and fails on
any prompt change or a drop below 83.3% SQL / 81.2% answers. It guards
everything around the model, not the model itself.

### C23. Quantization: rescoring needs oversampling, and binary needs more dimensions

On 1,000,000 reviews (384-dimension embeddings), int8 scalar quantization
with rescoring gave exactly the recall of int8 without it (0.898): rescoring
only re-sorts the candidates the quantized search found, so it changes
nothing unless more candidates are fetched first. With oversampling 2 it
reached 0.961, matching full precision (0.962) at a quarter of the vector
memory (384 MB against 1,536 MB); oversampling 4 added nothing, since the
remaining gap is the HNSW graph search's (ef 256 at full precision: 0.984).
Binary quantization stayed at 0.769 even with oversampling 8: it suits
embeddings of a thousand or more dimensions, not 384.

Two process slips along the way: a job started with a shell `&` gave no
completion notice, and the command that stopped it matched the proper
background job's command line too and stopped that one; the loading process
itself survived, so nothing was loaded twice.

### C24. A fine-tuned reranker that made ranking worse

`BAAI/bge-reranker-base` was fine-tuned on 1,692 question/review pairs: for
reviews from the 1-million sample, the local 7B wrote one question each
(generic ones, 307, were dropped), with two hard negatives from dense search
and one random. Trained for one epoch with in-batch negatives, it took 49
seconds on a Modal H100; on this laptop it first ran out of GPU memory and
then, at a smaller batch, crawled at 46 seconds a step while the machine
swapped.

On the 39 review questions, re-ordering hybrid search's top 50: hybrid
alone 25.1%, base reranker 25.4%, fine-tuned 20.5% precision@10 (the base
reranker scored the same on the laptop and on Modal, so the drop is the
fine-tuning's). Likely cause, not yet tested: each training question was
written from one review and trained to find that review, while other
reviews on the same topic counted as negatives; the evaluation questions are
broad and have many relevant reviews. Worth trying next: questions written
for a topic with several positives, or removing negatives that share the
question's product class.

Rerun with search filtered to each question's product class, as the planner
filters: hybrid 51.8%, base reranker 53.1%, fine-tuned 42.1%. The filter
doubles precision (most of the low unfiltered score was candidates from
other product classes), and the fine-tuned reranker still loses about ten
points. The remaining gap to the agent's 82% is mostly the rating filter
(most gold rules ask for low ratings), left off here on purpose.

### C25. Why the BIRD scores are low

The 7B scored 8 to 10% on the BIRD mini-dev sample and the fine-tuned 7B 2%.
Three checks on whether the setup, not the models, explains it:

* Column descriptions and example values from BIRD's own description
  files, added to the prompt (prompts about three times longer; the local
  context was raised to 8,192 tokens so none were cut): base 7B 8.0% to
  8.7%, fine-tuned 2.0% to 5.3% on vLLM. A small gain, not the explanation.
* The large hosted model (`gpt-oss-120b`, 97% on our TPC-DS questions)
  answers 8 of the first 31 BIRD questions correctly (26%) on the same
  scoring; its run continues on the free quota.
* Three of its misses, inspected: no rows (a filter on the wrong of two
  similar code columns), a ratio inverted, a different school returned.
  Genuinely wrong, not rejected by the scoring.

The current mini-dev release is 460 "challenging" questions of 500 over
databases with cryptic columns; low scores there are expected, and the
comparison between models on the same questions is what the table is for.

### C26. A token limit that handicapped the reasoning model

The text-to-SQL harness gave every model 1,024 tokens for its reply. That is
plenty for the 7B models, which answer directly, but `gpt-oss-120b` reasons
before it answers and its hidden reasoning counts against the same limit. Of
its first 91 BIRD replies, 15 hit the limit: 9 came back empty (the whole
budget spent on reasoning) and 6 stopped partway through the query, all
scored as wrong. The harness now takes `--max-tokens` (recorded in each
report), and the large model's BIRD run was restarted from the beginning at
4,096 tokens so every question is scored under the same setting. The other
rows keep 1,024: across their saved reports the longest vLLM reply was 658
tokens, and each of the two local Ollama BIRD runs had one reply of 150 that
reached the limit (a 7B that ran on, not reasoning). The large model's TPC-DS
run is unaffected: its longest reply was 756 tokens.
