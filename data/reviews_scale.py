"""Scale corpus for the week-4 retrieval experiments: a larger review sample.

Same source, sampler and parsing as data/reviews_load.py (byte ranges spread
across each source file, at the same pinned dataset revision as the main
sample), but written to its own Parquet files under data/reviews/scale/,
never to the warehouse: the agents and every published evaluation keep using
the 100,000-review sample. A different seed draws different ranges.

One category is sampled and written at a time, so memory stays bounded.

    uv run python -m data.reviews_scale --per-category 500000
"""

from __future__ import annotations

import dataclasses
import gc
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfFileSystem
from rich.console import Console

from analyst.config import settings
from data.reviews_load import CATEGORIES, sample_category

OUT = Path(__file__).parent / "reviews" / "scale"
console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


def pinned_revision() -> str:
    """The dataset revision the main sample was drawn from, so both match."""
    con = duckdb.connect(str(settings.resolved_warehouse_path()), read_only=True)
    try:
        row = con.execute("SELECT any_value(revision) FROM reviews_manifest").fetchone()
    finally:
        con.close()
    if not row or not row[0]:
        raise SystemExit("no reviews_manifest in the warehouse: run data/reviews_load.py first")
    return str(row[0])


@app.command()
def main(
    per_category: int = typer.Option(500_000, help="Reviews to keep per category."),
    strata: int = typer.Option(1_000, help="Number of file slices to read from."),
    read_kb: int = typer.Option(1_024, help="Bytes read per slice, in KB."),
    seed: int = typer.Option(43, help="Sampling seed (the main sample uses 42)."),
) -> None:
    revision = pinned_revision()
    fs = HfFileSystem()
    OUT.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        started = time.monotonic()
        reviews = sample_category(fs, revision, category, per_category, strata,
                                  read_kb * 1024, seed)
        table = pa.Table.from_pylist([dataclasses.asdict(r) for r in reviews])
        table = table.append_column("revision", pa.array([revision] * len(table)))
        path = OUT / f"{category}.parquet"
        pq.write_table(table, path)
        console.print(f"{category}: {len(table):,} reviews -> {path} "
                      f"({path.stat().st_size / 1e6:.0f} MB, {time.monotonic() - started:.0f} s)")
        del reviews, table
        gc.collect()


if __name__ == "__main__":
    app()
