# Retail Analyst Agent

A multi-agent analyst that answers business questions about a retail warehouse
and its customer reviews in plain English, and backs every number and quote
with a source. Ask "Which Electronics class had the most store returns in
2002, and what do reviewers complain about in it?" and the system plans the
work, queries the warehouse, searches the reviews, checks its own answer
against the evidence, and replies with the SQL it ran and the review IDs it
cited. Everything runs on a local open model.

> Status: weeks 1 and 2 done (four agents, conversation memory, evaluation,
> demo). Result tables below are filled only from this project's own
> evaluation runs, each linked to its report. Empty cells mean "not measured
> yet", never an estimate.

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
  named, and every cited review ID must have been retrieved. A failing
  answer is rewritten once; if it still fails it is marked as unverified.
- **Conversation memory** rewrites follow-ups ("And in 2001?") into
  standalone questions from the recent turns; code decides what counts as a
  follow-up, so standalone questions are never touched.
- **Demo:** a FastAPI service and a Streamlit chat UI that show the answer,
  the SQL and its result, the cited reviews and the reviewer's verdict.
- **Tracing:** every agent step, model call and tool call is traced with
  OpenTelemetry and can be browsed in Arize Phoenix.

## Data

- **Warehouse:** TPC-DS, the standard retail decision-support benchmark,
  generated locally in DuckDB at scale factor 0.1.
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

```
  Streamlit UI -> FastAPI -> memory (rewrite follow-ups)
                                |
                                v
                             Planner --> SQL analyst --> DuckDB (read-only)
                                |            (schema retrieval, join check, retries)
                                +-------> Review researcher --> Qdrant (BM25 + dense)
                                |
                                v
                          answer writer --> Reviewer --> answer with SQL and review IDs
                                               (one rewrite if a check fails)
```

The agents are a LangGraph state graph; each step runs only when the plan
needs it. Models are reached through an OpenAI-compatible client (Ollama
locally, Groq for a hosted model) with an on-disk response cache.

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

| Model | Exec. accuracy (TPC-DS) | Exec. accuracy (BIRD dev) | p50 / p95 latency | Cost / 1,000 queries |
|---|---|---|---|---|
| Large API model | | | | |
| Base 7B, no fine-tune | | | | |
| Fine-tuned 7B (vLLM) | | | | |

### Retrieval at scale (week 4)

| Setting | Recall@10 | p95 latency | Index size in memory |
|---|---|---|---|
| Full-precision embeddings | | | |
| int8 scalar quantization | | | |
| Binary quantization + rescoring | | | |
| + fine-tuned reranker | | | |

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
- **The reviewer checks the answer against the query result, not the query
  itself.** A wrong query that returns a plausible number passes; the join
  check covers two common kinds.

## What's next

- **Week 3:** LoRA fine-tune of the 7B on text-to-SQL, served with vLLM,
  compared against the base model and a large hosted model (the hosted
  baseline run is 23 of 50 questions done, limited by a free-tier daily
  quota, and is not reported until it is complete).
- **Week 4:** retrieval at scale: quantization, a fine-tuned reranker,
  caching and model routing.
- **Week 5:** governance (row-level security, masking, audit log),
  evaluation in CI, deployment.

## License

MIT
