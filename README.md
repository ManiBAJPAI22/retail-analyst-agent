<p align="center">
  <img src="docs/assets/banner.svg" alt="Retail Analyst Agent: planner, SQL analyst, review researcher and reviewer, with measured results" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ManiBAJPAI22/retail-analyst-agent/actions/workflows/ci.yml"><img src="https://github.com/ManiBAJPAI22/retail-analyst-agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
  <a href="https://manibajpai22--retail-demo-web.us-east.modal.run"><img src="https://img.shields.io/badge/demo-live-8b5cf6" alt="Live demo"></a>
</p>

# Retail Analyst Agent

A multi-agent analyst that answers business questions about a retail warehouse
and its customer reviews in plain English, and backs every number and quote
with a source. Ask "Which Electronics class had the most store returns in
2002, and what do reviewers complain about in it?" and the system plans the
work, queries the warehouse, searches the reviews, checks its own answer
against the evidence, and replies with the SQL it ran and the review IDs it
cited. Everything runs on open models: a 4-bit 7B on a laptop, or the base
and LoRA fine-tuned 7B served with vLLM.

> Status: weeks 1 to 5 done (agents, fine-tuned SQL model on vLLM,
> retrieval at scale, governance, evaluation in CI, public demo); one cell
> (the large hosted model on BIRD) is still running on a free daily quota. Progress is tracked in
> [docs/roadmap.md](docs/roadmap.md). Result tables are filled only from this
> project's own evaluation runs, each linked to its report. Empty cells mean
> "not measured yet", never an estimate.

**Live demo:** [manibajpai22--retail-demo-web.us-east.modal.run](https://manibajpai22--retail-demo-web.us-east.modal.run)
(warehouse questions only, 15 a day; the first answer after a pause takes a few
minutes while the model's GPU wakes up) · landing page on
[Hugging Face](https://huggingface.co/spaces/chippmonk/retail-analyst-agent).

## What it does

- **Planner** reads the question and decides what it needs: warehouse
  figures, customer reviews, or both, and which product class and rating to
  search reviews for (or to take the class from the query result, as in
  "which class had the most returns, and what do people say about it?").
- **SQL analyst** retrieves the relevant tables and business definitions,
  links values named in the question to real warehouse values, writes one
  read-only query, checks its joins before running it, and retries with the
  error (up to 3 times).
- **Review researcher** runs hybrid search (BM25 keywords plus dense vectors,
  fused) over 100,000 reviews, filtered by the planner's class and rating.
- **Reviewer** checks the written answer against the evidence: every number
  must appear in the query result or a review (years, small counts and
  numbers from the question excepted), the labels of a small result must be
  named, every cited review ID must have been retrieved, and an answer may
  not say there is no data when the result has rows. A failing answer is
  rewritten once; if the prose still contradicts the result, the answer is
  built from the result itself and marked as such.
- **Conversation memory** rewrites follow-ups ("And in 2001?") into
  standalone questions from the recent turns; code decides what counts as a
  follow-up, so standalone questions are never touched.
- **Demo:** a FastAPI service and a Streamlit chat UI that show the answer,
  the SQL and its result, the cited reviews and the reviewer's verdict.
- **Tracing:** every agent step, model call and tool call is traced with
  OpenTelemetry and can be browsed in Arize Phoenix.

## Data

- **Warehouse:** TPC-DS, the standard retail decision-support benchmark,
  generated locally in DuckDB at scale factor 0.1. Its sales and returns
  cover 1998 to 2002 (2003 holds only late returns), so questions about
  other years correctly return no data.
- **Reviews:** Amazon Reviews 2023 (McAuley Lab), 50,000 each from
  Electronics and Home and Kitchen, with real product metadata.
- A small mapping table (`data/category_map.csv`) links each product's Amazon
  category path to a TPC-DS item category and class, for example
  "Electronics > Home Audio" to Electronics / stereo. TPC-DS is synthetic, so
  the link is by category, not by product; products whose category has no
  matching TPC-DS class map at category level only.

No data is committed to the repository; the loaders generate or download it.
The review sample reads small byte ranges spread across each source file
instead of downloading the full files (23 GB and 31 GB).

## Architecture

```mermaid
flowchart TD
    U["Streamlit chat UI<br/>role picker"] --> API["FastAPI<br/>daily cap, one role per session"]
    API --> C{"Answer cache<br/>one per role"}
    C -- hit --> OUT
    C -- miss --> M["Conversation memory<br/>rewrites follow-ups"]
    M --> P["Planner<br/>JSON plan, checked in code"]

    P -- "needs figures" --> S["SQL analyst<br/>schema retrieval, value linking"]
    P -- "needs reviews only" --> RR
    P -- "neither" --> A

    S --> J{"Join check<br/>DuckDB parser"}
    J -- "bad join, error or no rows<br/>(up to 3 retries)" --> S
    J -- ok --> G["Governed DuckDB<br/>read-only, row access, masking"]
    G --> AUD[("Audit log")]
    G -- result --> R{"Reviews needed?"}

    R -- yes --> RR["Review researcher<br/>hybrid search, plan's filters"]
    RR --> Q[("Qdrant<br/>BM25 + dense, RRF")]
    Q --> A
    R -- no --> A["Answer writer<br/>sees query, result, reviews"]

    A --> V{"Reviewer<br/>citations, numbers, labels,<br/>denials, periods"}
    V -- "fails, first time" --> A
    V -- "still contradicts result" --> F["Answer built from<br/>the result"]
    V -- ok --> OUT["Answer + SQL + review IDs"]
    F --> OUT

    subgraph Models["Models (OpenAI-compatible client, disk cache)"]
        direction LR
        BASE["Base 7B on vLLM<br/>planner, writer, memory"]
        LORA["LoRA 7B on vLLM<br/>SQL analyst"]
        LOCAL["Ollama 7B<br/>local runs"]
    end
    P -.-> BASE
    A -.-> BASE
    M -.-> BASE
    S -.-> LORA
```

The agents are a LangGraph state graph; each step runs only when the plan
needs it. Every model is reached through one OpenAI-compatible client
(Ollama locally, vLLM on Modal for the base and fine-tuned models, Groq for
the large hosted model) with an on-disk response cache. The reviewer's
checks are code, not a model, so they are exact and repeatable.

## Repository layout

```
src/analyst/agents/     planner, SQL analyst, researcher, reviewer, memory, graph
src/analyst/tools/      read-only SQL runner, join check, schema docs and index
src/analyst/retrieval/  embedding, Qdrant index and hybrid search
src/analyst/llm/        model client: cache, retries, rate limits
src/analyst/api/, ui/   demo service and chat UI
data/                   warehouse and review loaders, category mapping
eval/                   question sets, gold-answer builder, runners, scoring, results
docs/                   challenges.md (what went wrong) and findings.md (model behaviour)
```

## Results

Execution accuracy means a query returns the same result as the reference SQL,
not that the text matches.

### End-to-end evaluation

Local model `qwen2.5-coder:7b` (Ollama) for every agent. Two question sets:
**dev**, 50 questions used to find and fix failures, and **held-out**, 40
questions written afterwards and committed before any agent ran on them, so
they show how well the fixes generalise.

| Setup | Questions | Answer accuracy | SQL exec. accuracy | Review precision@10 | Citations valid | p50 / p95 latency | Run |
|---|---|---|---|---|---|---|---|
| Single agent (baseline) | dev | 13.5% | 13.5% | 29.6% | 100% | 13.5 s / 104.3 s | [report](eval/results/20261221T120858Z_baseline_ollama_qwen2.5-coder-7b.md) |
| Full four-agent system | dev | 86.5% | 86.5% | 82.5% | 100% | 24.6 s / 57.6 s | [report](eval/results/20261221T183618Z_full_ollama_qwen2.5-coder-7b.md) |
| Single agent (baseline) | held-out | 25.0% | 15.6% | 24.0% | 100% | 18.1 s / 81.7 s | [report](eval/results/20261222T090641Z_baseline_heldout_ollama_qwen2.5-coder-7b.md) |
| Full four-agent system | held-out | **81.2%** | **81.2%** | 82.7% | 100% | 24.5 s / 80.2 s | [report](eval/results/20261222T092401Z_full_heldout_ollama_qwen2.5-coder-7b.md) |

- Accuracy is strict: SQL must reproduce every column of the reference
  result, and answers must state each reference value. A lenient score,
  reported beside it, accepts a ranking without its count column, plural
  labels and corrected typos: full system 91.9% / 89.2% (SQL / answers) on
  dev, 90.6% / 87.5% on held-out. Definitions: `eval/scoring.py`.
- Review relevance is judged by transparent keyword rules, which miss
  paraphrases, so precision is a lower bound. Recall@10 is in the reports.
- Citations valid: every review ID cited in an answer was among the reviews
  retrieved for it. The reviewer agent also checks every number and quote
  against the query result and the reviews.
- Latency is model plus tool time on a laptop; no API cost (local model).
- Conversation memory (8 conversations, 9 follow-ups): at the same commit,
  follow-up answers were 0% correct without memory and 75% with it
  ([without](eval/results/20261221T145634Z_conv_full_nomemory_ollama_qwen2.5-coder-7b.md),
  [with](eval/results/20261221T145010Z_conv_full_memory_ollama_qwen2.5-coder-7b.md));
  87.5% after the later SQL fixes
  ([report](eval/results/20261221T184225Z_conv_full_memory_ollama_qwen2.5-coder-7b.md)).
- What went wrong along the way, and what was measured about it:
  [docs/challenges.md](docs/challenges.md) and [docs/findings.md](docs/findings.md).

### Text-to-SQL model (week 3)

LoRA fine-tune of `Qwen2.5-Coder-7B-Instruct` (PEFT + TRL, 1 epoch, 13,259
examples: TPC-DS pairs checked by running them, plus BIRD train), trained in
56 minutes on one H100 on Modal (about $4) and served with vLLM alongside the
base model. One query per question, no retries; TPC-DS uses the SQL
analyst's exact prompt, BIRD is a fixed 150-question sample of mini-dev.

| Model | Exec. accuracy, TPC-DS (69) | of which held-out (32) | Exec. accuracy, BIRD sample (150) | p50 / p95 latency, TPC-DS | Cost / 1,000 queries |
|---|---|---|---|---|---|
| Large hosted model (gpt-oss-120b, Groq) | 97.1% | 96.9% | in progress (free-tier quota; rerun with a 4,096-token limit, see C26) | 1.1 s / 1.9 s | $0.46 |
| Base 7B, 4-bit, laptop (Ollama) | 65.2% | 68.8% | 10.0% | 14.3 s / 39.2 s | no API cost |
| Base 7B, vLLM on H100 | 68.1% | 71.9% | 8.0% | 1.0 s / 1.2 s | $0.19 |
| **Fine-tuned 7B, vLLM on H100** | **75.4%** | **84.4%** | 2.0% | 1.0 s / 1.3 s | $0.22 |

In the full agent, switching only the SQL analyst to the fine-tuned model
(every role on vLLM, same H100):

| Full agent | Dev SQL | Dev answers | Held-out SQL | Held-out answers |
|---|---|---|---|---|
| All roles base 7B | 86.5% | 78.4% | 90.6% | 81.2% |
| SQL analyst fine-tuned | 94.6% | 91.9% | 100.0% | 87.5% |
| + answer built from the result when the prose contradicts it | 94.6% | 94.6% | 100.0% | 96.9% |
| + answer writer sees the query's filters (the demo's setup) | 94.6% | 97.3% | 100.0% | 96.9% |

- Fine-tuning helps on this warehouse, in the model alone and more so inside
  the agent, but it does worse than the base model on unfamiliar BIRD
  databases: it copied BIRD-train's `T1`/`T2` alias style and binds columns
  to the wrong alias ([findings F9](docs/findings.md)). The large hosted
  model is far more accurate on its own, at about twice the cost per query.
  A cascade that escalates to it only when the 7B's query fails reaches
  79.7% on TPC-DS, escalating 4%: most of the 7B's wrong queries run without
  an error, so failure is a weak routing signal (`eval/routing.py`).
- The held-out questions are not fully blind for the fine-tuned model: its
  training measures were chosen after their failures were seen. BIRD is the
  independent check.
- Costs: Groq at its published $0.15 / $0.60 per million input / output
  tokens; vLLM at the H100's $0.001192 per second times the GPU time per
  query measured with 16 queries in flight (serving time only: idle time and
  cold starts are extra). Details and
  sources: `eval/report_sql_models.py`, [docs/challenges.md](docs/challenges.md) C19 to C21.

### Retrieval at scale (week 4)

1,000,000 Amazon reviews (a separate draw from the agents' 100,000), embedded
with `bge-small-en-v1.5` (384 dimensions) and served by a native Qdrant
1.21 server on this laptop. Recall@10 is against exact (brute-force) search
on full precision, over 1,000 queries; latency is one query at a time.
Vector memory is computed from the format; quantized collections also keep
full-precision originals on disk for rescoring.

| Setting | Recall@10 | p50 / p95 latency | Vectors in RAM |
|---|---|---|---|
| Full precision, HNSW default | 0.962 | 1.6 ms / 3.5 ms | 1,536 MB |
| Full precision, HNSW ef 256 | 0.984 | 2.4 ms / 2.9 ms | 1,536 MB |
| int8 scalar, no rescoring | 0.898 | 1.1 ms / 1.4 ms | 384 MB |
| **int8 scalar, rescored, oversampling 2** | **0.961** | 1.8 ms / 2.4 ms | **384 MB** |
| Binary, rescored, oversampling 8 | 0.769 | 2.4 ms / 3.0 ms | 48 MB |
| Binary, no rescoring | 0.399 | 1.1 ms / 1.3 ms | 48 MB |

Reranking, measured separately: each review question's top 50 from hybrid
search over the agents' 100,000 reviews, re-ordered; precision@10 against the
keyword-rule gold sets (39 questions), with search unfiltered and filtered to
the question's product class as the planner does (the rating filter the
planner also applies is left off, to measure ranking).

| Reranking | Precision@10, unfiltered | Precision@10, class filter | Time per question (H100) |
|---|---|---|---|
| Hybrid search only | 25.1% | 51.8% | |
| Base reranker (`bge-reranker-base`) | 25.4% | 53.1% | 0.07 s |
| Fine-tuned reranker | 20.5% | 42.1% | 0.06 s |

The fine-tuned reranker made ranking worse; why is discussed in
[docs/challenges.md](docs/challenges.md) C24.

int8 with rescoring over twice the candidates matches full precision at a
quarter of the memory; binary quantization loses too much on 384-dimension
embeddings. Report: [`eval/results/retrieval_scale/`](eval/results/retrieval_scale/),
script: `eval/retrieval_scale.py`.

### Governance (week 5)

Every query runs on a read-only DuckDB connection as a role. Restricted tables
are shadowed by temporary views of the same name, so the model's SQL runs
unchanged against only what the role may see; naming the real tables through
the database or a table function is rejected before the query runs
(`src/analyst/governance/`, tests in `tests/test_governance.py`).

| Role | Rows | Personal data | 2001 store return records |
|---|---|---|---|
| `admin` | all | visible | 5,578 |
| `analyst` | all | masked (`***`) | 5,578 |
| `manager_tx` | customers with a Texas address | masked | 401 |
| `manager_ga` | customers with a Georgia address | masked | 277 |

Every question, query, role, row count and timing is appended to an audit log
(`data/audit/audit.jsonl`).

### Evaluation in CI

Each push generates a small TPC-DS warehouse in the workflow (DuckDB's
generator is deterministic) and replays 98 recorded model responses for 48
warehouse questions. A prompt change that misses the recording, or accuracy
below the recorded 83.3% SQL / 81.2% answers (local 7B), fails the build
(`eval/ci_eval.py`). Two questions whose gold result has ties are left out.

### Public demo

The API and the Streamlit UI run in one CPU container on Modal; the agents call
the fine-tuned 7B through vLLM on an L4 GPU that scales to zero after two
idle minutes. The demo answers warehouse questions only (the review data is
licensed for research), is capped at 15 questions a day by a counter kept
outside the container, and lets you pick a role to see row-level access at
work. The first answer after an idle period waits a few minutes for the GPU.

## How to run

Prerequisites: Python 3.12 (managed by `uv`) and [Ollama](https://ollama.com)
with the model pulled (`ollama pull qwen2.5-coder:7b`). Docker is optional.

```bash
uv sync --extra api --extra ui            # install dependencies
cp .env.example .env                      # then edit as needed
# Qdrant: set QDRANT_PATH=data/qdrant_local in .env for embedded mode,
# or run the server with `docker compose up -d qdrant`

uv run python data/tpcds_load.py          # generate the warehouse (sf 0.1)
uv run python data/reviews_load.py        # sample 50k reviews per category
uv run python data/products_load.py       # product titles + category paths
uv run python data/build_mapping.py       # map products onto TPC-DS classes
uv run python -m analyst.retrieval.index  # embed + index reviews into Qdrant
```

Evaluation:

```bash
uv run python -m eval.build_questions                 # dev set gold answers
uv run python -m eval.build_questions --set heldout   # held-out set gold answers
uv run python -m eval.run_eval --agent full           # or baseline, sql_analyst, multi_agent
uv run python -m eval.run_eval --agent full --set heldout
uv run python -m eval.run_conversations --agent full --memory
uv run python -m eval.rescore <run id>                # re-score a run with the current scorer
```

Each run writes its traces to `eval/runs/` and a report to `eval/results/`,
recording the commit it ran and a hash of the question file.

Demo (API plus chat UI):

```bash
uv run uvicorn analyst.api.app:app --host 127.0.0.1 --port 8000
uv run streamlit run src/analyst/ui/app.py      # in a second terminal
```

The API (`POST /ask`, `DELETE /sessions/{id}`, `GET /health`) runs the full
four-agent system with conversation memory, one conversation per session.
Questions are answered one at a time: the model client, DuckDB connection and
Qdrant store are shared. With embedded Qdrant, the API and the evaluation
runner cannot run at the same time (one process holds the store's lock).

Tracing (optional): start Arize Phoenix with
`uvx --from arize-phoenix phoenix serve` and set
`PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006` in `.env`.

Developer checks:

```bash
uv run ruff check .
uv run mypy
uv run pytest                                   # all tests (needs the data and Ollama)
uv run pytest -m "not requires_data and not requires_llm"   # what CI runs
```

An LLM is not needed for data loading, embedding or indexing. Model responses
are cached on disk, so repeating an evaluation run costs nothing and returns
the same answers.

## Limitations

- **Small, synthetic warehouse.** TPC-DS at scale factor 0.1 has one store,
  and reviews link to it by product category, not by product.
- **Accuracy was tuned on the dev set.** The held-out set exists to measure
  that, and is not used for tuning; the full system scores about 5 points
  lower on it.
- **Review relevance is judged by keyword rules,** so retrieval precision is
  a lower bound.
- **A 7B model is slow on a laptop:** a typical combined question takes about
  40 seconds of model and tool time, and the slowest close to 100.
- **The fine-tuned SQL model is specialised.** It beats the base model on
  this warehouse but is worse on unfamiliar BIRD databases.
- **The public demo is small by design:** warehouse questions only, 15 a
  day, and a cold GPU start of a few minutes.
- **The reviewer checks the answer against the query result, not the query
  itself.** A wrong query that returns a plausible number passes; the join
  check covers two common kinds.

## What's next

- The large hosted model's BIRD score (running on Groq's free daily quota).
- One retraining run with TPC-DS data only, to confirm the source of the
  fine-tuned model's BIRD regression ([findings F9](docs/findings.md)).

## License

MIT, see [LICENSE](LICENSE). The data is not covered: TPC-DS is generated
locally, Amazon Reviews 2023 and BIRD keep their own terms.
