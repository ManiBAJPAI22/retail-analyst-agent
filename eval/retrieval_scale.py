"""Retrieval at scale: quantization on 1 million reviews, measured against exact search.

Three steps, each resumable or repeatable:

* `embed`: the scale sample (data/reviews_scale.py) is embedded once with the
  project's dense model into a memory-mapped float32 file, in chunks, so an
  interruption resumes where it stopped and every collection below uses the
  same vectors.
* `load`: the same vectors go into three Qdrant collections on the native
  server: full precision in RAM; int8 scalar quantization and binary
  quantization with the compact vectors in RAM and the full-precision
  originals on disk (the setting that saves memory, which is the point).
* `bench`: 1,000 queries (titles of reviews from the main sample, which is a
  different draw) are searched in each setting. Ground truth is exact
  (brute-force) search on full precision. Reported: recall@10 against it,
  p50 / p95 latency, vector memory (computed from the format) and storage on
  disk (measured).

    uv run python -m eval.retrieval_scale embed
    uv run python -m eval.retrieval_scale load
    uv run python -m eval.retrieval_scale bench
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import typer

from analyst.config import settings

ROOT = Path(__file__).resolve().parents[1]
SCALE = ROOT / "data" / "reviews" / "scale"
VECTORS = SCALE / "dense_f32.npy"
PROGRESS = SCALE / "dense_progress.json"
QDRANT_URL = os.environ.get("SCALE_QDRANT_URL", "http://127.0.0.1:6333")
STORAGE = ROOT / "data" / "qdrant_server" / "storage" / "collections"
OUT = ROOT / "eval" / "results" / "retrieval_scale"
DIM = 384
CHUNK = 20_000
K = 10

CONFIGS = {  # name -> how its search is run
    "scale_f32": {"quantization": None},
    "scale_int8": {"quantization": "int8"},
    "scale_binary": {"quantization": "binary"},
}

app = typer.Typer(add_completion=False, help=__doc__)


def corpus() -> list[str]:
    from analyst.retrieval.index import passage_text

    con = duckdb.connect()
    rows = con.execute(f"SELECT title, text FROM '{SCALE}/*.parquet' ORDER BY review_id").fetchall()
    return [passage_text(t, x) for t, x in rows]


@app.command()
def embed() -> None:
    from analyst.retrieval.embed import Embedder

    texts = corpus()
    n = len(texts)
    done = json.loads(PROGRESS.read_text())["done"] if PROGRESS.exists() else 0
    mode = "r+" if VECTORS.exists() else "w+"
    vecs = np.lib.format.open_memmap(VECTORS, mode=mode, dtype=np.float32, shape=(n, DIM))
    embedder = Embedder()
    started = time.monotonic()
    for start in range(done, n, CHUNK):
        end = min(start + CHUNK, n)
        vecs[start:end] = embedder.dense_passages(texts[start:end])
        vecs.flush()
        PROGRESS.write_text(json.dumps({"done": end, "of": n}))
        rate = (end - done) / (time.monotonic() - started)
        print(f"{end:,} / {n:,} embedded ({rate:.0f} a second)", flush=True)


def _client() -> Any:
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL, timeout=600)


@app.command()
def load(batch: int = typer.Option(2_000)) -> None:
    from qdrant_client import models

    vecs = np.load(VECTORS, mmap_mode="r")
    n = int(json.loads(PROGRESS.read_text())["done"])
    assert n == len(vecs), "embed has not finished"
    client = _client()
    for name, cfg in CONFIGS.items():
        quant: Any = None
        if cfg["quantization"] == "int8":
            quant = models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True))
        elif cfg["quantization"] == "binary":
            quant = models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=True))
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE,
                                               on_disk=quant is not None),
            quantization_config=quant,
        )
        started = time.monotonic()
        for start in range(0, n, batch):
            end = min(start + batch, n)
            client.upload_collection(name, vectors=np.asarray(vecs[start:end]),
                                     ids=list(range(start, end)), batch_size=batch, wait=False)
        # Wait until the index is built, so the benchmark measures HNSW search.
        while (info := client.get_collection(name)).status != models.CollectionStatus.GREEN:
            time.sleep(10)
        print(f"{name}: {info.points_count:,} points, indexed "
              f"{info.indexed_vectors_count:,}, {time.monotonic() - started:.0f} s", flush=True)


def queries(n: int = 1_000) -> list[str]:
    con = duckdb.connect(str(settings.resolved_warehouse_path()), read_only=True)
    titles = [t for (t,) in con.execute(
        "SELECT title FROM reviews WHERE length(title) >= 15 ORDER BY review_id").fetchall()]
    return random.Random(7).sample(titles, n)


def disk_mb(name: str) -> float:
    path = STORAGE / name
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


@app.command()
def bench(n_queries: int = typer.Option(1_000)) -> None:
    from qdrant_client import models

    from analyst.retrieval.embed import Embedder

    client = _client()
    embedder = Embedder()
    qs = queries(n_queries)
    qv = [embedder.dense_query(q).tolist() for q in qs]
    n_points = client.get_collection("scale_f32").points_count or 0

    def search(name: str, v: list[float], params: Any) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        hits = client.query_points(name, query=v, limit=K, search_params=params).points
        return [int(h.id) for h in hits], time.perf_counter() - t0

    truth = [search("scale_f32", v, models.SearchParams(exact=True))[0] for v in qv]
    settings_to_run = [
        ("full precision (HNSW)", "scale_f32", models.SearchParams(), 4 * DIM),
        ("full precision (HNSW, ef 256)", "scale_f32", models.SearchParams(hnsw_ef=256), 4 * DIM),
        ("int8 scalar, rescored", "scale_int8", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True)), DIM),
        ("int8 scalar, no rescoring", "scale_int8", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=False)), DIM),
        # Rescoring only re-sorts the candidates found; oversampling fetches more first.
        ("int8 scalar, rescored (oversampling 2)", "scale_int8", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)), DIM),
        ("int8 scalar, rescored (oversampling 4)", "scale_int8", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True, oversampling=4.0)), DIM),
        ("binary, rescored (oversampling 3)", "scale_binary", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True, oversampling=3.0)), DIM / 8),
        ("binary, rescored (oversampling 8)", "scale_binary", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True, oversampling=8.0)),
         DIM / 8),
        ("binary, no rescoring", "scale_binary", models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=False)), DIM / 8),
    ]
    rows = []
    for label, name, params, bytes_per_vector in settings_to_run:
        for v in qv[:20]:  # warm up caches and the connection
            search(name, v, params)
        results = [search(name, v, params) for v in qv]
        recall = statistics.mean(len(set(ids) & set(t)) / K
                                 for (ids, _), t in zip(results, truth, strict=True))
        lat = sorted(s * 1000 for _, s in results)
        rows.append({
            "setting": label, "collection": name, "recall_at_10": round(recall, 4),
            "p50_ms": round(lat[len(lat) // 2], 2), "p95_ms": round(lat[int(0.95 * len(lat))], 2),
            "vector_memory_mb": round(n_points * bytes_per_vector / 1e6, 1),
            "disk_mb": round(disk_mb(name), 1),
        })
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    meta = {"points": n_points, "queries": len(qs), "k": K, "embed_model": settings.embed_model,
            "qdrant": client.info().version if hasattr(client, "info") else None,
            "ground_truth": "exact search on full precision"}
    (OUT / f"{stamp}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}/{stamp}.json")


if __name__ == "__main__":
    app()
