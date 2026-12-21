# Retail Analyst Agent

A multi-agent analyst that answers business questions about a retail warehouse
and its customer reviews in plain English, and backs every number and quote with
a source. Ask "Why did Electronics returns rise in the North region last
quarter?" and the system plans the work, queries the warehouse, searches the
reviews, checks its own answer against the evidence, and replies with the SQL it
ran and the review IDs it cited.

> Status: in active development. Result tables below are filled only from this
> project's own evaluation runs. Empty cells mean "not measured yet", never an
> estimate.

## What it does

- **Planner agent** splits a question into steps, picks tools, and keeps
  conversation memory so follow-ups like "and for the North region?" work.
- **SQL analyst agent** retrieves the relevant schema, writes read-only SQL,
  runs it, reads any error, and retries.
- **Review researcher agent** runs hybrid search (keyword plus vectors) over the
  reviews and returns passages with their review IDs.
- **Reviewer agent** rejects any answer whose numbers are not in the query
  results or whose quotes are not in a retrieved passage.

## Data

- **Warehouse:** TPC-DS, the standard retail decision-support benchmark
  (generated locally in DuckDB).
- **Reviews:** Amazon Reviews 2023 (McAuley Lab), Electronics and
  Home and Kitchen categories for development.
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
        UI  ->  API  ->  Planner  ->  SQL analyst  (DuckDB / Postgres, read-only)
                             |     ->  Review researcher  (hybrid search + Qdrant)
                             v
                          Reviewer  ->  answer with cited SQL and review IDs
```

## Results

Execution accuracy means a query returns the same result as the reference SQL,
not that the text matches.

### End-to-end evaluation

| Setup | Answer accuracy | SQL exec. accuracy | Retrieval recall@10 | Faithfulness | p95 latency | Cost / question |
|---|---|---|---|---|---|---|
| Single agent (no reviewer) baseline | | | | | | |
| Full four-agent system | | | | | | |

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

Prerequisites: Python 3.12 (managed by `uv`), Docker.

```bash
uv sync                                   # install dependencies
cp .env.example .env                      # then edit as needed
docker compose up -d qdrant               # vector index server
# or skip the server: set QDRANT_PATH=data/qdrant_local in .env to use
# Qdrant's embedded mode (same API; fine for development)

uv run python data/tpcds_load.py          # generate the warehouse (sf 0.1)
uv run python data/reviews_load.py        # sample 50k reviews per category
uv run python data/products_load.py       # product titles + category paths
uv run python data/build_mapping.py       # map products onto TPC-DS classes
uv run python -m analyst.retrieval.index  # embed + index reviews into Qdrant

uv run python -m eval.build_questions    # compute gold answers
uv run python -m eval.run_eval           # run the evaluation set
```

Demo (API plus chat UI):

```bash
uv sync --extra api --extra ui
uv run uvicorn analyst.api.app:app --host 127.0.0.1 --port 8000
uv run streamlit run src/analyst/ui/app.py      # in a second terminal
```

The API (`POST /ask`, `DELETE /sessions/{id}`, `GET /health`) runs the full
four-agent system with conversation memory, one conversation per session.
Answers come back with the SQL that ran, its result, the cited reviews and the
reviewer's verdict; the UI shows all of them. Questions are answered one at a
time: the model client, DuckDB connection and embedded Qdrant store are shared.
With embedded Qdrant, the API and the evaluation runner cannot run at the same
time (one process holds the store's lock).

Developer checks:

```bash
uv run ruff check .
uv run mypy
uv run pytest
```

An LLM provider is optional for data loading, embedding and indexing. The
baseline agent and the evaluation runner need one; set `LLM_PROVIDER` and the
matching key in `.env` (see `.env.example`). LLM responses are cached on disk so
repeated evaluation runs cost nothing.

## License

MIT
