"""Map each sampled product onto a TPC-DS item category and class.

`category_map.csv` is a small, hand-written table: each row maps an Amazon
category path prefix (for example "Electronics > Home Audio") onto a TPC-DS
category and class (Electronics / stereo). For each product the longest
matching prefix wins; a product with no matching path falls back to its source
category's default row, which maps at category level only (no class).

This is a deliberate simplification: TPC-DS is synthetic and its items are not
the Amazon products, so the link is by category, not by product.

Writes:
  product_map    one row per product: TPC-DS category, class, and the rule used
  review_facts   view joining reviews, product titles and the mapping

    uv run python data/build_mapping.py
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow as pa
import typer
from rich.console import Console
from rich.table import Table

from analyst.config import settings

MAP_PATH = Path(__file__).with_name("category_map.csv")
SEP = " > "

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class Rule:
    source_category: str
    path: tuple[str, ...]  # empty = default rule for the source category
    tpcds_category: str
    tpcds_class: str | None


def load_rules(path: Path = MAP_PATH) -> list[Rule]:
    with path.open(newline="") as f:
        return [
            Rule(
                source_category=row["source_category"],
                path=tuple(row["amazon_path"].split(SEP)) if row["amazon_path"] else (),
                tpcds_category=row["tpcds_category"],
                tpcds_class=row["tpcds_class"] or None,
            )
            for row in csv.DictReader(f)
        ]


def match(source_category: str, categories: list[str], rules: list[Rule]) -> Rule:
    """Longest rule path that is a prefix of the product's category path."""
    best: Rule | None = None
    for rule in rules:
        if rule.source_category != source_category:
            continue
        n = len(rule.path)
        if tuple(categories[:n]) == rule.path and (best is None or n > len(best.path)):
            best = rule
    if best is None:
        raise ValueError(f"no default rule for source category {source_category!r}")
    return best


def validate_against_tpcds(rules: list[Rule], con: duckdb.DuckDBPyConnection) -> None:
    known = set(
        con.execute("SELECT DISTINCT i_category, i_class FROM item").fetchall()
    ) | {(c,) for (c,) in con.execute("SELECT DISTINCT i_category FROM item").fetchall()}
    bad = [
        r
        for r in rules
        if ((r.tpcds_category, r.tpcds_class) if r.tpcds_class else (r.tpcds_category,))
        not in known
    ]
    if bad:
        raise SystemExit(f"category_map.csv names TPC-DS values that do not exist: {bad}")


@app.command()
def main() -> None:
    rules = load_rules()
    con = duckdb.connect(str(settings.resolved_warehouse_path()))
    try:
        validate_against_tpcds(rules, con)
        products = con.execute("SELECT category, parent_asin, categories FROM products").fetchall()
        rows = []
        hits: dict[Rule, int] = dict.fromkeys(rules, 0)
        for category, parent_asin, categories in products:
            rule = match(category, list(categories), rules)
            hits[rule] += 1
            rows.append(
                {
                    "category": category,
                    "parent_asin": parent_asin,
                    "tpcds_category": rule.tpcds_category,
                    "tpcds_class": rule.tpcds_class,
                    "matched_path": SEP.join(rule.path) or None,
                }
            )
        con.register("rows_arrow", pa.Table.from_pylist(rows))
        con.execute("CREATE OR REPLACE TABLE product_map AS SELECT * FROM rows_arrow")
        con.unregister("rows_arrow")
        defaults = [
            {"category": r.source_category, "tpcds_category": r.tpcds_category}
            for r in rules
            if not r.path
        ]
        con.register("defaults_arrow", pa.Table.from_pylist(defaults))
        con.execute("CREATE OR REPLACE TABLE category_defaults AS SELECT * FROM defaults_arrow")
        con.unregister("defaults_arrow")
        # Reviews whose product has no metadata still map at category level via the default.
        con.execute(
            """
            CREATE OR REPLACE VIEW review_facts AS
            SELECT r.review_id, r.category AS source_category, r.parent_asin,
                   p.title AS product_title,
                   coalesce(m.tpcds_category, d.tpcds_category) AS tpcds_category,
                   m.tpcds_class, r.rating, r.title, r.text, r.review_ts,
                   r.helpful_vote, r.verified_purchase
            FROM reviews r
            LEFT JOIN products p USING (category, parent_asin)
            LEFT JOIN product_map m USING (category, parent_asin)
            LEFT JOIN category_defaults d USING (category)
            """
        )
        con.execute("CHECKPOINT")
        unused = [r for r, n in hits.items() if n == 0 and r.path]
        for r in unused:
            console.print(f"[yellow]rule matched no products: {SEP.join(r.path)}[/yellow]")
        _report(con)
    finally:
        con.close()


def _report(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute(
        """
        SELECT source_category, count(*) AS reviews,
               count(product_title) AS with_title,
               count(tpcds_class) AS with_class
        FROM review_facts GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    table = Table(title="Review coverage")
    for col in ("source", "reviews", "product title", "TPC-DS class"):
        table.add_column(col)
    for source, n, titled, classed in rows:
        table.add_row(source, f"{n:,}", f"{titled / n:.1%}", f"{classed / n:.1%}")
    console.print(table)


if __name__ == "__main__":
    app()
