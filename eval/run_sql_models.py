"""Compare text-to-SQL models: one query per question, no retries, execution-scored.

This measures the model alone, not the agent pipeline: the model gets the
question and the schema, writes one query, and the query's result is
compared with the reference query's.

Suites:

* `tpcds`: the dev and held-out questions that have gold SQL (69), with
  exactly the SQL analyst's prompt (system prompt plus retrieved schema).
  Scored like the end-to-end eval: strict (every reference column) and
  lenient (the columns the question asks for).
* `bird`: a fixed sample of BIRD mini-dev (official 500-question subset of
  BIRD dev, SQLite), stratified by database, seed 7. Scored the BIRD way:
  the predicted and reference results are equal as sets of rows.

Models are reached through any OpenAI-compatible endpoint, responses are
cached, and latency and token counts are recorded for the cost column:

    uv run python -m eval.run_sql_models --suite tpcds --provider ollama
    uv run python -m eval.run_sql_models --suite bird --provider groq --model openai/gpt-oss-120b
    uv run python -m eval.run_sql_models --suite bird --base-url https://...modal.run/v1 --model sql
"""

from __future__ import annotations

import json
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer

from analyst.agents.sql_analyst import SQL_SYSTEM, extract_sql
from analyst.config import settings
from analyst.llm.client import DiskCache, LLMClient, QuotaExhausted
from eval.run_eval import HERE, QUESTION_SETS, _git_commit
from eval.scoring import result_matches

BIRD_DIR = HERE.parent / "data" / "raw" / "bird" / "dev_20240627"
BIRD_SAMPLE = 150
SQLITE_TIMEOUT_S = 30.0
OUT = HERE / "results" / "sql_models"

app = typer.Typer(add_completion=False, help=__doc__)


# --- suites ---------------------------------------------------------------------------------


def tpcds_items() -> list[dict[str, Any]]:
    from analyst.tools.schema_index import SchemaIndex
    from analyst.tools.sql import SqlRunner

    schema = SchemaIndex(SqlRunner())
    items = []
    for set_name, path in QUESTION_SETS.items():
        for line in path.read_text().splitlines():
            q = json.loads(line)
            if not q.get("gold_sql"):
                continue
            ctx = schema.retrieve(q["question"])
            items.append({
                "id": q["id"], "set": set_name, "question": q,
                "messages": [{"role": "system", "content": SQL_SYSTEM.format(schema=ctx.text)},
                             {"role": "user", "content": q["question"]}],
            })
    return items


def bird_sample() -> list[dict[str, Any]]:
    """BIRD_SAMPLE mini-dev questions, stratified by database, fixed by the seed."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("birdsql/bird_mini_dev", "data/mini_dev_sqlite.jsonl",
                           repo_type="dataset", revision="main")
    text = Path(path).read_text()
    rows = json.loads(text) if text.lstrip().startswith("[") else \
        [json.loads(line) for line in text.splitlines() if line.strip()]
    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["question_id"]):
        by_db[r["db_id"]].append(r)
    rng = random.Random(7)
    picked: list[dict[str, Any]] = []
    for db in sorted(by_db):
        share = round(BIRD_SAMPLE * len(by_db[db]) / len(rows))
        picked += rng.sample(by_db[db], min(max(share, 1), len(by_db[db])))
    return sorted(picked, key=lambda r: r["question_id"])[:BIRD_SAMPLE]


def bird_items(described: bool = False) -> list[dict[str, Any]]:
    """BIRD prompts; `described` adds column descriptions and example values."""
    from training.bird import load_descriptions, messages, render_schema

    tables = {t["db_id"]: t for t in json.loads((BIRD_DIR / "dev_tables.json").read_text())}
    if described:
        schemas = {}
        for db, t in tables.items():
            db_dir = BIRD_DIR / "dev_databases" / db
            schemas[db] = render_schema(t, load_descriptions(db_dir), db_dir / f"{db}.sqlite")
        return [{"id": f"bird-{r['question_id']}", "set": "bird", "question": r,
                 "messages": messages(schemas[r["db_id"]], r["question"], r.get("evidence"))}
                for r in bird_sample()]
    return [{"id": f"bird-{r['question_id']}", "set": "bird", "question": r,
             "messages": messages(render_schema(tables[r["db_id"]]), r["question"],
                                  r.get("evidence"))}
            for r in bird_sample()]


# --- scoring --------------------------------------------------------------------------------


def run_sqlite(db: str, sql: str) -> list[tuple[Any, ...]]:
    path = BIRD_DIR / "dev_databases" / db / f"{db}.sqlite"
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    deadline = time.monotonic() + SQLITE_TIMEOUT_S
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def score_bird(item: dict[str, Any], sql: str | None) -> dict[str, Any]:
    q = item["question"]
    if sql is None:
        return {"correct": False, "error": "no SQL in the reply"}
    try:
        pred = run_sqlite(q["db_id"], sql)
    except Exception as e:  # any SQLite error or the timeout is a wrong answer
        return {"correct": False, "error": f"{type(e).__name__}: {e}"[:300]}
    gold = run_sqlite(q["db_id"], q["SQL"])
    return {"correct": set(pred) == set(gold), "error": None}


def score_tpcds(item: dict[str, Any], sql: str | None, runner: Any) -> dict[str, Any]:
    q = item["question"]
    if sql is None:
        return {"correct": False, "correct_lenient": False, "error": "no SQL in the reply"}
    res = runner.run(sql)
    if not res.ok:
        return {"correct": False, "correct_lenient": False, "error": res.error[:300]}
    gold = q["gold_result"]
    keys = [gold["columns"].index(k) for k in q.get("answer_keys", [])] or \
        list(range(len(gold["columns"])))
    strict = result_matches(gold["columns"], gold["rows"], res.rows, q["ordered"])
    key_rows = [[row[k] for k in keys] for row in gold["rows"]]
    lenient = result_matches([gold["columns"][k] for k in keys], key_rows, res.rows, q["ordered"])
    return {"correct": strict, "correct_lenient": lenient, "error": None}


# --- runner ---------------------------------------------------------------------------------


def endpoint(provider: str, base_url: str, model: str) -> tuple[str, str, str]:
    if base_url:  # e.g. the vLLM server on Modal, which requires VLLM_API_KEY from .env
        return base_url, settings.vllm_api_key or "not-needed", model
    if provider == "groq":
        return settings.groq_base_url, settings.groq_api_key or "", model or settings.groq_model
    return settings.ollama_base_url, "ollama", model or settings.ollama_model


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(p * len(s)))], 2)


@app.command()
def main(
    suite: str = typer.Option("tpcds", help="tpcds, bird, or bird_desc (with column notes)."),
    provider: str = typer.Option("ollama", help="ollama or groq (ignored with --base-url)."),
    model: str = typer.Option("", help="Model name (default: the provider's from .env)."),
    base_url: str = typer.Option("", help="Any OpenAI-compatible endpoint, e.g. vLLM."),
    label: str = typer.Option("", help="Name for the model in reports (default: model)."),
    limit: int = typer.Option(0, help="Only the first N questions (0: all)."),
    concurrency: int = typer.Option(1, help="Questions in flight at once (throughput runs)."),
    no_cache: bool = typer.Option(False, help="Always call the model (needed to time it)."),
    max_tokens: int = typer.Option(
        1024, help="Reply token limit. Reasoning models (gpt-oss) spend hidden reasoning "
                   "tokens from it, so they need more than the 7B models' 1024."),
) -> None:
    url, key, model_name = endpoint(provider, base_url, model)
    llm = LLMClient(base_url=url, api_key=key, model=model_name,
                    cache=None if no_cache else DiskCache(settings.resolved_cache_dir()))
    if suite not in ("tpcds", "bird", "bird_desc"):
        raise SystemExit("suite must be tpcds, bird or bird_desc")
    items = tpcds_items() if suite == "tpcds" else bird_items(described=suite == "bird_desc")
    if limit:
        items = items[:limit]
    runner = None
    if suite == "tpcds":
        from analyst.tools.sql import SqlRunner
        runner = SqlRunner()
    commit = _git_commit()
    rows: list[dict[str, Any]] = []
    stopped = None
    replies: dict[str, Any] = {}
    wall_started = time.monotonic()
    if concurrency > 1:  # all model calls first, in parallel; scoring after, in order
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            got = pool.map(lambda it: llm.chat(it["messages"], max_tokens=max_tokens), items)
            replies = {it["id"]: r for it, r in zip(items, got, strict=True)}
    wall_seconds = time.monotonic() - wall_started
    for i, item in enumerate(items, 1):
        try:
            reply = replies.get(item["id"]) or llm.chat(item["messages"], max_tokens=max_tokens)  # type: ignore[arg-type]
        except QuotaExhausted as e:
            stopped = f"quota at {item['id']} ({i - 1} of {len(items)} done): {e}"
            break
        sql = extract_sql(reply.content)
        s = score_tpcds(item, sql, runner) if suite == "tpcds" else score_bird(item, sql)
        rows.append({"id": item["id"], "set": item["set"], "sql": sql, **s,
                     "latency_s": round(reply.latency_s, 3), "cached": reply.cached,
                     "input_tokens": reply.usage.input_tokens,
                     "output_tokens": reply.usage.output_tokens})
        print(f"[{i:>3}/{len(items)}] {item['id']:<10} {'Y' if s['correct'] else 'n'}"
              f"{'' if s.get('error') is None else '  ' + s['error'][:70]}", flush=True)
    if stopped:
        print(f"Stopped: {stopped}. Rerun later; answered questions replay from the cache.")
        raise SystemExit(3)

    def acc(rs: list[dict[str, Any]], k: str = "correct") -> float | None:
        vals = [r[k] for r in rs if k in r]
        return round(sum(vals) / len(vals), 4) if vals else None

    lat = [r["latency_s"] for r in rows]
    summary: dict[str, Any] = {
        "n": len(rows), "accuracy": acc(rows), "accuracy_lenient": acc(rows, "correct_lenient"),
        "by_set": {s: {"n": len(rs), "accuracy": acc(rs),
                       "accuracy_lenient": acc(rs, "correct_lenient")}
                   for s in sorted({r["set"] for r in rows})
                   for rs in [[r for r in rows if r["set"] == s]]},
        "p50_latency_s": pct(lat, 0.5), "p95_latency_s": pct(lat, 0.95),
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows)),
        "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in rows)),
    }
    if concurrency > 1:  # throughput: model time for the whole set, all in flight together
        summary.update({"concurrency": concurrency, "wall_seconds_all": round(wall_seconds, 2),
                        "seconds_per_query": round(wall_seconds / len(rows), 4)})
    meta = {"suite": suite, "model": model_name, "label": label or model_name, "base_url": url,
            "commit": commit, "max_tokens": max_tokens,
            "run_at": datetime.now(tz=UTC).isoformat(), "items": len(items)}
    OUT.mkdir(parents=True, exist_ok=True)
    slug = (label or model_name).replace("/", "_").replace(":", "-")
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    path = OUT / f"{stamp}_{suite}_{slug}.json"
    path.write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=2,
                               default=str))
    print(json.dumps({"meta": meta, "summary": summary}, indent=2))
    print(f"wrote {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    app()
