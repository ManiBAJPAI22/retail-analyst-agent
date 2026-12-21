"""Read-only SQL runner: guards, limits and error reporting. Uses a temporary DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from analyst.tools.sql import SqlRunner, check_statement


@pytest.fixture
def runner(tmp_path: Path) -> SqlRunner:
    db = tmp_path / "w.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE t AS SELECT range AS n FROM range(500)")
    con.close()
    r = SqlRunner(db, timeout_s=1.0, max_rows=10)
    yield r
    r.close()


def test_select_returns_rows_and_columns(runner: SqlRunner) -> None:
    res = runner.run("SELECT count(*) AS c FROM t")
    assert res.ok and res.columns == ["c"] and res.rows == [[500]]


def test_rows_are_capped_and_flagged(runner: SqlRunner) -> None:
    res = runner.run("SELECT n FROM t ORDER BY n")
    assert len(res.rows) == 10 and res.truncated
    assert "truncated" in res.to_text()


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "DROP TABLE t",
        "INSERT INTO t VALUES (1)",
        "ATTACH 'other.db'",
        "COPY t TO 'out.csv'",
        "SELECT 1; DROP TABLE t",
        "-- comment only",
    ],
)
def test_non_select_statements_are_refused(runner: SqlRunner, sql: str) -> None:
    res = runner.run(sql)
    assert not res.ok
    assert runner.run("SELECT count(*) FROM t").rows == [[500]]


def test_writes_are_rejected_by_the_database_too(tmp_path: Path, runner: SqlRunner) -> None:
    # Even a statement that slipped past the text check would hit a read-only connection.
    con = runner._connect()
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE x (a INT)")


def test_local_files_cannot_be_read(tmp_path: Path, runner: SqlRunner) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    res = runner.run(f"SELECT * FROM read_csv('{secret}')")
    assert not res.ok


def test_errors_are_returned_as_text_for_the_agent(runner: SqlRunner) -> None:
    res = runner.run("SELECT missing_col FROM t")
    assert not res.ok and "missing_col" in res.error
    assert res.to_text().startswith("ERROR:")


def test_long_queries_time_out(runner: SqlRunner) -> None:
    res = runner.run("SELECT count(*) FROM range(100000000) a, range(100000) b")
    assert not res.ok and "timed out" in res.error
    assert runner.run("SELECT 1").ok  # connection still usable afterwards


def test_check_statement_allows_with_and_trailing_semicolon() -> None:
    assert check_statement("WITH x AS (SELECT 1) SELECT * FROM x;") is None
    assert check_statement("  select 1  ") is None
