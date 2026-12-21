"""Load product metadata for the products in the review sample.

Product titles are shown in citations, and the Amazon category path of each
product (for example Electronics > Headphones, Earbuds & Accessories >
Headphones) is what `category_map.csv` maps onto TPC-DS item classes.

Only products that appear in the `reviews` table are kept, read from the same
dataset revision the reviews came from:

  * Electronics metadata is on the Hub as Parquet. DuckDB reads just the needed
    columns (about 200 MB of the 2 GB, mostly titles) straight from the Hub.
  * Home_and_Kitchen metadata exists only as an 11.8 GB JSONL file. It is
    streamed once in parallel byte ranges; each line's product ID is found with
    a byte search, and only matching lines (about 1%) are parsed. Nothing but
    the matching rows is kept.

    uv run python data/products_load.py                                 # both
    uv run python data/products_load.py --category Electronics          # one
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

import duckdb
import pyarrow as pa
import typer
from huggingface_hub import HfFileSystem
from rich.console import Console

from analyst.config import settings

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"
PARQUET_CATEGORIES = {"Electronics"}  # categories whose metadata the Hub has as Parquet
MARKER = b'"parent_asin": "'

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)

SCHEMA = pa.schema(
    [
        ("category", pa.string()),
        ("parent_asin", pa.string()),
        ("title", pa.string()),
        ("main_category", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("store", pa.string()),
        ("price", pa.float64()),
        ("average_rating", pa.float64()),
        ("rating_number", pa.int64()),
    ]
)


def extract_parent_asin(line: bytes) -> str | None:
    """Pull the product ID out of a raw JSONL line without parsing the JSON."""
    i = line.find(MARKER)
    if i < 0:
        return None
    start = i + len(MARKER)
    end = line.find(b'"', start)
    return line[start:end].decode() if end > start else None


def _float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "", "None") else None
    except (TypeError, ValueError):
        return None


def to_row(rec: dict, category: str) -> dict:
    rating_number = rec.get("rating_number")
    return {
        "category": category,
        "parent_asin": rec["parent_asin"],
        "title": (rec.get("title") or "").strip(),
        "main_category": rec.get("main_category"),
        "categories": list(rec.get("categories") or []),
        "store": rec.get("store"),
        "price": _float(rec.get("price")),
        "average_rating": _float(rec.get("average_rating")),
        "rating_number": int(rating_number) if rating_number is not None else None,
    }


def scan_range(
    read_block: Any, start: int, end: int, wanted: set[str], category: str, block: int
) -> list[dict]:
    """Scan the lines that *start* in [start, end) and keep those for wanted products.

    `read_block(offset, size)` returns file bytes. Reading begins one byte early so a
    line starting exactly at `start` is recognised as ours; the range reads past
    `end` only to finish the last line it owns.
    """
    out: list[dict] = []
    offset = max(start - 1, 0)
    buf = b""
    pos = offset  # file offset of buf[0]
    aligned = start == 0
    while True:
        chunk = read_block(offset, block)
        offset += len(chunk)
        buf += chunk
        if not aligned:
            nl = buf.find(b"\n")
            if nl < 0:
                if not chunk:
                    return out
                continue
            buf, pos, aligned = buf[nl + 1 :], pos + nl + 1, True
        s = 0
        while True:
            nl = buf.find(b"\n", s)
            if nl < 0:
                break
            if pos + s >= end:
                return out
            line = buf[s:nl]
            asin = extract_parent_asin(line)
            if asin in wanted:
                out.append(to_row(json.loads(line), category))
            s = nl + 1
        buf, pos = buf[s:], pos + s
        if pos >= end:
            return out
        if not chunk:  # EOF: a final line without a trailing newline
            if buf.strip():
                asin = extract_parent_asin(buf)
                if asin in wanted:
                    out.append(to_row(json.loads(buf), category))
            return out


def load_from_jsonl(
    fs: HfFileSystem, revision: str, category: str, wanted: set[str], workers: int, block: int
) -> list[dict]:
    path = f"datasets/{REPO_ID}@{revision}/raw/meta_categories/meta_{category}.jsonl"
    size = fs.info(path)["size"]
    # Many more ranges than workers, so progress is smooth and stragglers are short.
    n_ranges = workers * 8
    bounds = [size * i // n_ranges for i in range(n_ranges + 1)]
    done_bytes = 0
    lock = threading.Lock()
    started = time.monotonic()
    console.print(f"{category}: scanning {size / 1e9:.1f} GB in {n_ranges} ranges")

    def work(i: int) -> list[dict]:
        nonlocal done_bytes
        start, end = bounds[i], bounds[i + 1]
        with fs.open(path, "rb", block_size=block, cache_type="none") as f:

            def read_block(offset: int, n: int) -> bytes:
                f.seek(offset)
                return f.read(n)

            rows = scan_range(read_block, start, end, wanted, category, block)
        with lock:
            done_bytes += end - start
            elapsed = time.monotonic() - started
            console.print(
                f"  {done_bytes / size:6.1%}  {done_bytes / 1e9:5.1f} GB  "
                f"{done_bytes / 1e6 / elapsed:5.1f} MB/s"
            )
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(work, range(n_ranges)))
    return [row for part in parts for row in part]


def load_from_parquet(revision: str, category: str, wanted: set[str]) -> list[dict]:
    glob = f"hf://datasets/{REPO_ID}@{revision}/raw_meta_{category}/*.parquet"
    con = duckdb.connect()
    try:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.register("wanted", pa.table({"parent_asin": sorted(wanted)}))
        with console.status(f"{category}: reading metadata columns from Parquet"):
            table = con.sql(
                f"""
                SELECT parent_asin, title, main_category, categories, store,
                       price, average_rating, rating_number
                FROM read_parquet('{glob}')
                WHERE parent_asin IN (SELECT parent_asin FROM wanted)
                """
            ).to_arrow_table()
    finally:
        con.close()
    return [to_row(rec, category) for rec in table.to_pylist()]


def _connect_with_retry(path: str, read_only: bool) -> duckdb.DuckDBPyConnection:
    """DuckDB allows one writer process; wait briefly if another step holds the file."""
    for attempt in range(30):
        try:
            return duckdb.connect(path, read_only=read_only)
        except duckdb.IOException:
            if attempt == 29:
                raise
            time.sleep(2)
    raise AssertionError("unreachable")


def write(path: str, category: str, rows: list[dict]) -> None:
    con = _connect_with_retry(path, read_only=False)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                category VARCHAR, parent_asin VARCHAR, title VARCHAR,
                main_category VARCHAR, categories VARCHAR[], store VARCHAR,
                price DOUBLE, average_rating DOUBLE, rating_number BIGINT,
                PRIMARY KEY (category, parent_asin)
            )
            """
        )
        con.execute("DELETE FROM products WHERE category = ?", [category])
        con.register("rows_arrow", pa.Table.from_pylist(rows, schema=SCHEMA))
        # A product can appear more than once in the source; keep one row per product.
        con.execute(
            """
            INSERT INTO products
            SELECT * EXCLUDE (rn) FROM (
                SELECT *, row_number() OVER (PARTITION BY parent_asin) AS rn FROM rows_arrow
            ) WHERE rn = 1
            """
        )
        con.unregister("rows_arrow")
        con.execute("CHECKPOINT")
    finally:
        con.close()


@app.command()
def main(
    category: Annotated[
        list[str] | None,
        typer.Option(help="Category to load (repeatable). Default: every sampled category."),
    ] = None,
    workers: int = typer.Option(8, help="Parallel range readers for JSONL metadata."),
    block_mb: int = typer.Option(8, help="Read size per request for JSONL metadata, in MB."),
) -> None:
    category = category or ["Electronics", "Home_and_Kitchen"]
    path = str(settings.resolved_warehouse_path())
    con = _connect_with_retry(path, read_only=True)
    try:
        revision = con.execute("SELECT any_value(revision) FROM reviews_manifest").fetchone()[0]
        wanted_by_cat = {
            cat: {
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT parent_asin FROM reviews WHERE category = ?", [cat]
                ).fetchall()
            }
            for cat in category
        }
    finally:
        con.close()

    fs = HfFileSystem()
    for cat in category:
        wanted = wanted_by_cat[cat]
        if cat in PARQUET_CATEGORIES:
            rows = load_from_parquet(revision, cat, wanted)
        else:
            rows = load_from_jsonl(fs, revision, cat, wanted, workers, block_mb << 20)
        write(path, cat, rows)
        found = len({r["parent_asin"] for r in rows})
        console.print(
            f"[green]{cat}: metadata for {found:,} of {len(wanted):,} sampled products "
            f"({found / len(wanted):.1%})[/green]"
        )


if __name__ == "__main__":
    app()
