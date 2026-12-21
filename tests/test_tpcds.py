"""Checks the generated TPC-DS warehouse. Skipped unless the file exists."""

from __future__ import annotations

import duckdb
import pytest

from analyst.config import settings

pytestmark = pytest.mark.requires_data

WAREHOUSE = settings.resolved_warehouse_path()


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    if not WAREHOUSE.exists():
        pytest.skip(f"warehouse not generated at {WAREHOUSE}; run data/tpcds_load.py")
    connection = duckdb.connect(str(WAREHOUSE), read_only=True)
    yield connection
    connection.close()


def test_core_tables_have_rows(con: duckdb.DuckDBPyConnection) -> None:
    for table in ("store_sales", "store_returns", "item", "customer", "date_dim"):
        (count,) = con.execute(f"SELECT count(*) FROM {table}").fetchone()
        assert count > 0, f"{table} is empty"


def test_returns_join_to_sales(con: duckdb.DuckDBPyConnection) -> None:
    # A returned ticket should reference a real sale: sanity check on referential shape.
    (joined,) = con.execute(
        """
        SELECT count(*)
        FROM store_returns r
        JOIN store_sales s
          ON r.sr_item_sk = s.ss_item_sk
         AND r.sr_ticket_number = s.ss_ticket_number
        """
    ).fetchone()
    assert joined > 0
