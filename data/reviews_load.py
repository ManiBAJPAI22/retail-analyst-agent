"""Sample Amazon Reviews 2023 (McAuley Lab) into the local DuckDB warehouse.

The source files are large JSONL files on the Hugging Face Hub (Electronics is
about 23 GB, Home_and_Kitchen about 31 GB) and the dataset's loading script is no
longer supported by `datasets`. Rather than download them, this loader reads
small byte ranges at seeded offsets across each file:

  * the file is split into N equal strata and one random offset is drawn in each,
    so the sample covers the whole file instead of its first rows;
  * each range read is a few hundred KB; partial lines at both ends are dropped;
  * the dataset revision (commit sha) is pinned and recorded, so a rerun with the
    same seed reproduces the same sample.

The files are ordered by reviewer, not by product, so each range already spans
hundreds of products. About 50 MB is downloaded per category.

Review IDs are content hashes of (reviewer, product, timestamp), so they are
stable across reruns. The reviewer ID is used for the hash only and is not
stored.

    uv run python data/reviews_load.py                      # 50k per category
    uv run python data/reviews_load.py --per-category 5000  # quick dev sample
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import duckdb
import pyarrow as pa
import typer
from huggingface_hub import HfApi, HfFileSystem
from rich.console import Console
from rich.table import Table

from analyst.config import settings

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"
# Amazon category name in the dataset -> short prefix used in review IDs.
CATEGORIES: dict[str, str] = {"Electronics": "ELEC", "Home_and_Kitchen": "HOME"}
MIN_TEXT_CHARS = 20  # drop one-word reviews ("Great!"): they carry no evidence

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class Review:
    review_id: str
    category: str
    parent_asin: str
    asin: str
    rating: float
    title: str
    text: str
    review_ts: datetime
    helpful_vote: int
    verified_purchase: bool
    has_images: bool


def review_id(prefix: str, user_id: str, parent_asin: str, timestamp: int) -> str:
    digest = hashlib.sha1(f"{user_id}|{parent_asin}|{timestamp}".encode()).hexdigest()
    return f"{prefix}-{digest[:12]}"


def stratified_offsets(file_size: int, strata: int, read_bytes: int, seed: int) -> list[int]:
    """One seeded random offset inside each of `strata` equal slices of the file."""
    rng = random.Random(seed)
    span = (file_size - read_bytes) // strata
    return [i * span + rng.randrange(span) for i in range(strata)]


def parse_chunk(buf: bytes, at_file_start: bool) -> list[dict]:
    lines = buf.split(b"\n")
    # The first line is partial unless we started at byte 0; the last is always partial.
    body = lines[:-1] if at_file_start else lines[1:-1]
    out = []
    for line in body:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # defensive: a cut multi-byte boundary would land here
    return out


def to_review(raw: dict, category: str, prefix: str) -> Review | None:
    text = (raw.get("text") or "").strip()
    if len(text) < MIN_TEXT_CHARS:
        return None
    return Review(
        review_id=review_id(prefix, raw["user_id"], raw["parent_asin"], raw["timestamp"]),
        category=category,
        parent_asin=raw["parent_asin"],
        asin=raw.get("asin") or raw["parent_asin"],
        rating=float(raw["rating"]),
        title=(raw.get("title") or "").strip(),
        text=text,
        review_ts=datetime.fromtimestamp(raw["timestamp"] / 1000, tz=UTC),
        helpful_vote=int(raw.get("helpful_vote") or 0),
        verified_purchase=bool(raw.get("verified_purchase")),
        has_images=bool(raw.get("images")),
    )


def select_stratified(chunks: list[list[Review]], per_stratum: int, total: int) -> list[Review]:
    """Take up to `per_stratum` unique reviews from each slice, then top up from the rest.

    Duplicates (same review_id) are dropped wherever they appear, so the sample
    stays evenly spread over the file even when some slices are short.
    """
    seen: set[str] = set()
    primary: list[Review] = []
    reserve: list[Review] = []
    for chunk in chunks:
        taken = 0
        for r in chunk:
            if r.review_id in seen:
                continue
            seen.add(r.review_id)
            if taken < per_stratum:
                primary.append(r)
                taken += 1
            else:
                reserve.append(r)
    return (primary + reserve)[:total]


def sample_category(
    fs: HfFileSystem,
    revision: str,
    category: str,
    per_category: int,
    strata: int,
    read_bytes: int,
    seed: int,
) -> list[Review]:
    path = f"datasets/{REPO_ID}@{revision}/raw/review_categories/{category}.jsonl"
    size = fs.info(path)["size"]
    # Per-category seed so the two files are not sampled at the same relative offsets.
    cat_seed = seed + int(hashlib.sha1(category.encode()).hexdigest()[:8], 16)
    offsets = stratified_offsets(size, strata, read_bytes, cat_seed)
    per_stratum = math.ceil(per_category / strata)
    # The source has exact duplicate lines (same reviewer, product, time and text), and
    # short reviews are dropped, so take a reserve from each slice to top up from.
    with_reserve = math.ceil(per_stratum * 1.25)

    def fetch(offset: int) -> list[Review]:
        with fs.open(path, "rb", block_size=read_bytes, cache_type="none") as f:
            f.seek(offset)
            buf = f.read(read_bytes)
        reviews = []
        for raw in parse_chunk(buf, at_file_start=offset == 0):
            r = to_review(raw, category, CATEGORIES[category])
            if r is not None:
                reviews.append(r)
            if len(reviews) == with_reserve:
                break
        return reviews

    status = f"{category}: reading {strata} ranges of {read_bytes // 1024} KB"
    with console.status(status), ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(fetch, offsets))
    out = select_stratified(chunks, per_stratum, per_category)
    if len(out) < per_category:
        console.print(
            f"[yellow]{category}: got {len(out):,} of {per_category:,} requested; "
            "raise --strata or --read-kb for more.[/yellow]"
        )
    return out[:per_category]


def write(con: duckdb.DuckDBPyConnection, reviews: list[Review], manifest: list[dict]) -> None:
    cols = Review.__dataclass_fields__.keys()
    table = pa.Table.from_pylist([{c: getattr(r, c) for c in cols} for r in reviews])
    con.register("reviews_arrow", table)
    con.execute("CREATE OR REPLACE TABLE reviews AS SELECT * FROM reviews_arrow")
    con.unregister("reviews_arrow")
    con.execute("ALTER TABLE reviews ADD PRIMARY KEY (review_id)")
    con.register("manifest_arrow", pa.Table.from_pylist(manifest))
    con.execute("CREATE OR REPLACE TABLE reviews_manifest AS SELECT * FROM manifest_arrow")
    con.unregister("manifest_arrow")
    con.execute("CHECKPOINT")


@app.command()
def main(
    per_category: int = typer.Option(50_000, help="Reviews to keep per category."),
    strata: int = typer.Option(200, help="Number of file slices to read from."),
    read_kb: int = typer.Option(256, help="Bytes read per slice, in KB."),
    seed: int = typer.Option(42, help="Sampling seed (same seed + revision = same sample)."),
    revision: str = typer.Option("", help="Dataset commit sha; default = current main."),
) -> None:
    revision = revision or HfApi().dataset_info(REPO_ID).sha or "main"
    console.print(f"Sampling {REPO_ID}@{revision[:10]} (seed {seed})")
    fs = HfFileSystem()

    all_reviews: list[Review] = []
    manifest: list[dict] = []
    for category in CATEGORIES:
        reviews = sample_category(
            fs, revision, category, per_category, strata, read_kb * 1024, seed
        )
        all_reviews.extend(reviews)
        manifest.append(
            {
                "category": category,
                "source": f"hf://datasets/{REPO_ID}/raw/review_categories/{category}.jsonl",
                "revision": revision,
                "seed": seed,
                "strata": strata,
                "read_bytes": read_kb * 1024,
                "rows": len(reviews),
                "loaded_at": datetime.now(tz=UTC),
            }
        )

    path = settings.resolved_warehouse_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        write(con, all_reviews, manifest)
        _report(con)
    finally:
        con.close()


def _report(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute(
        """
        SELECT category, count(*), count(DISTINCT parent_asin), round(avg(rating), 2),
               min(review_ts)::DATE, max(review_ts)::DATE
        FROM reviews GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    table = Table(title="Sampled reviews")
    for col in ("category", "reviews", "products", "avg rating", "earliest", "latest"):
        table.add_column(col)
    for row in rows:
        table.add_row(*(f"{v:,}" if isinstance(v, int) else str(v) for v in row))
    console.print(table)


if __name__ == "__main__":
    app()
