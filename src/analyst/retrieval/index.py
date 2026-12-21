"""Embed the sampled reviews and index them in Qdrant.

Each review becomes one point with a dense vector (semantic search) and a BM25
sparse vector (keyword search), so hybrid search needs no re-index. The payload
carries what the agents cite and filter on: review ID, product title, TPC-DS
category and class, rating, date, and the full review text.

Point IDs are derived from review IDs, so a rerun overwrites rather than
duplicates. The embedding model and point count are recorded in the
`index_manifest` table of the warehouse.

    uv run python -m analyst.retrieval.index                 # all reviews
    uv run python -m analyst.retrieval.index --limit 2000    # quick dev index
    uv run python -m analyst.retrieval.index --recreate      # drop and rebuild
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

import duckdb
import typer
from qdrant_client import QdrantClient, models
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeRemainingColumn

from analyst.config import settings
from analyst.retrieval.embed import Embedder
from analyst.retrieval.store import COLLECTION, DENSE, SPARSE, create_collection, get_client

# Fixed namespace: the same review ID always maps to the same Qdrant point ID.
POINT_NAMESPACE = uuid.UUID("6f1d3c2a-9b8e-4f7a-a5d2-3c4b5e6f7a8b")

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


def point_id(review_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, review_id))


def passage_text(title: str | None, text: str) -> str:
    title = (title or "").strip()
    return f"{title}\n{text}" if title else text


def to_payload(row: dict[str, Any]) -> dict[str, Any]:
    ts = row["review_ts"]
    return {
        "review_id": row["review_id"],
        "source_category": row["source_category"],
        "tpcds_category": row["tpcds_category"],
        "tpcds_class": row["tpcds_class"],
        "parent_asin": row["parent_asin"],
        "product_title": row["product_title"],
        "rating": row["rating"],
        "review_ts": ts.astimezone(UTC).isoformat() if ts is not None else None,
        "helpful_vote": row["helpful_vote"],
        "verified_purchase": row["verified_purchase"],
        "title": row["title"],
        "text": row["text"],
    }


def load_rows(limit: int | None) -> list[dict[str, Any]]:
    con = duckdb.connect(str(settings.resolved_warehouse_path()), read_only=True)
    try:
        # Review IDs are hashes, so ordering by them gives a deterministic mixed subset.
        sql = "SELECT * FROM review_facts ORDER BY review_id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    finally:
        con.close()


def build(client: QdrantClient, embedder: Embedder, rows: list[dict[str, Any]], batch: int) -> None:
    columns = (
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("embedding + indexing", total=len(rows))
        for start in range(0, len(rows), batch):
            chunk = rows[start : start + batch]
            texts = [passage_text(r["title"], r["text"]) for r in chunk]
            dense = embedder.dense_passages(texts)
            sparse = embedder.sparse_passages(texts)
            client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(
                        id=point_id(r["review_id"]),
                        vector={
                            DENSE: d.tolist(),
                            SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                        },
                        payload=to_payload(r),
                    )
                    for r, d, s in zip(chunk, dense, sparse, strict=True)
                ],
                wait=True,
            )
            progress.advance(task, len(chunk))


def record_manifest(embedder: Embedder, points: int, seconds: float) -> None:
    con = duckdb.connect(str(settings.resolved_warehouse_path()))
    try:
        con.execute(
            """
            CREATE OR REPLACE TABLE index_manifest AS SELECT
              ? AS collection, ? AS embed_model, ? AS dim, ? AS sparse_model,
              ? AS points, ? AS seconds, ? AS device, ? AS backend, ? AS built_at
            """,
            [
                COLLECTION,
                embedder.model_name,
                embedder.dim,
                "Qdrant/bm25",
                points,
                round(seconds, 1),
                embedder.device,
                "embedded" if settings.resolved_qdrant_path() else settings.qdrant_url,
                datetime.now(tz=UTC),
            ],
        )
    finally:
        con.close()


@app.command()
def main(
    limit: int = typer.Option(0, help="Index only this many reviews (0 = all)."),
    batch: int = typer.Option(512, help="Reviews per embed + upsert batch."),
    recreate: bool = typer.Option(False, help="Drop the collection first."),
) -> None:
    rows = load_rows(limit or None)
    embedder = Embedder()
    client = get_client()
    try:
        if recreate and client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        if not client.collection_exists(COLLECTION):
            create_collection(client, embedder.dim)
        console.print(
            f"Indexing {len(rows):,} reviews with {embedder.model_name} on {embedder.device}"
        )
        started = time.monotonic()
        build(client, embedder, rows, batch)
        elapsed = time.monotonic() - started
        points = client.count(COLLECTION, exact=True).count
    finally:
        client.close()
    record_manifest(embedder, points, elapsed)
    console.print(
        f"[green]{points:,} points in '{COLLECTION}' "
        f"({len(rows) / elapsed:.0f} reviews/s)[/green]"
    )


if __name__ == "__main__":
    app()
