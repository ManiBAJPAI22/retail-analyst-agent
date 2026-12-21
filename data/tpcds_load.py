"""Generate a TPC-DS retail warehouse into a local DuckDB file.

TPC-DS is the standard retail decision-support benchmark: stores, items,
customers, store / web / catalog sales and returns, promotions and more. DuckDB
ships a `tpcds` extension that generates the data in-process, so there is no
external download and nothing is committed to the repository.

    uv run python data/tpcds_load.py              # scale factor 0.1 (about 100 MB)
    uv run python data/tpcds_load.py --sf 1       # about 1 GB
    uv run python data/tpcds_load.py --force      # regenerate over existing tables
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import typer
from rich.console import Console
from rich.table import Table

from analyst.config import settings

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)

# A representative slice to report after loading, so a bad run is obvious.
KEY_TABLES = [
    "store_sales",
    "store_returns",
    "web_sales",
    "web_returns",
    "catalog_sales",
    "item",
    "customer",
    "store",
    "date_dim",
    "promotion",
]


def _loaded_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
    ).fetchall()
    return {r[0] for r in rows}


def load(warehouse_path: Path, sf: float, force: bool) -> None:
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(warehouse_path))
    try:
        existing = _loaded_tables(con)
        if "store_sales" in existing and not force:
            console.print(
                f"[yellow]Warehouse already populated at {warehouse_path}. "
                "Use --force to regenerate.[/yellow]"
            )
            _report(con)
            return

        console.print(f"Installing tpcds extension and generating data at sf={sf} ...")
        con.execute("INSTALL tpcds")
        con.execute("LOAD tpcds")
        # dsdgen overwrites the TPC-DS tables in the current database.
        con.execute("CALL dsdgen(sf = ?)", [sf])
        con.execute("CHECKPOINT")
        console.print(f"[green]Done. Warehouse written to {warehouse_path}[/green]")
        _report(con)
    finally:
        con.close()


def _report(con: duckdb.DuckDBPyConnection) -> None:
    table = Table(title="TPC-DS row counts")
    table.add_column("table")
    table.add_column("rows", justify="right")
    for name in KEY_TABLES:
        try:
            (count,) = con.execute(f"SELECT count(*) FROM {name}").fetchone()
        except duckdb.Error:
            count = "-"
        table.add_row(name, f"{count:,}" if isinstance(count, int) else str(count))
    console.print(table)


@app.command()
def main(
    sf: float = typer.Option(0.1, help="TPC-DS scale factor (0.1 ~ 100 MB, 1 ~ 1 GB)."),
    force: bool = typer.Option(False, help="Regenerate even if tables already exist."),
) -> None:
    load(settings.resolved_warehouse_path(), sf=sf, force=force)


if __name__ == "__main__":
    app()
