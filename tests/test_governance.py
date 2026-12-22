"""Governance: row-level access, masking, bypass refusal and the audit log."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from analyst.config import settings
from analyst.governance.policy import ROLES, Role, check_access, view_sql
from analyst.governance.runner import AuditLog, GovernedSqlRunner

# --- no data needed ---------------------------------------------------------------------


@pytest.mark.parametrize(("sql", "allowed"), [
    ("SELECT count(*) FROM store_sales", True),
    ("SELECT count(*) FROM main.store_sales", True),
    ("WITH x AS (SELECT * FROM customer) SELECT count(*) FROM x", True),
    ("SELECT count(*) FROM tpcds.store_sales", False),
    ("SELECT count(*) FROM TPCDS.main.store_sales", False),
    ("SELECT (SELECT count(*) FROM tpcds.main.customer) AS n", False),
    ("SELECT * FROM query_table('store_sales')", False),
    ("SELECT * FROM temp.main.customer", False),
])
def test_check_access(sql: str, allowed: bool) -> None:
    assert (check_access(sql, "tpcds") is None) == allowed


def test_view_masks_text_and_numbers_and_filters_rows() -> None:
    cols = [("c_customer_sk", "BIGINT"), ("c_first_name", "VARCHAR"), ("c_birth_year", "INTEGER"),
            ("c_current_addr_sk", "BIGINT")]
    sql = view_sql("tpcds", "customer", cols, Role("m", states=("TX",)))
    assert sql is not None
    assert "'***'::VARCHAR AS c_first_name" in sql and "NULL::INTEGER AS c_birth_year" in sql
    assert "c_current_addr_sk IN (SELECT ca_address_sk" in sql and "ca_state IN ('TX')" in sql
    assert view_sql("tpcds", "customer", cols, ROLES["admin"]) is None  # nothing restricted
    assert view_sql("tpcds", "item", [("i_item_sk", "BIGINT")], ROLES["manager_tx"]) is None


def test_audit_log_appends_lines(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a" / "audit.jsonl")
    log.record(user="u", role="r", sql="SELECT 1", ok=True)
    log.record(user="u", role="r", sql="SELECT 2", ok=False)
    assert [e["sql"] for e in log.read()] == ["SELECT 1", "SELECT 2"] and "ts" in log.read()[0]


# --- on the warehouse ---------------------------------------------------------------------



def _warehouse() -> Path:
    path = settings.resolved_warehouse_path()
    if not path.exists():
        pytest.skip("warehouse not built")
    return path


def _direct(sql: str) -> list[tuple]:
    con = duckdb.connect(str(_warehouse()), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _runner(role: str, tmp_path: Path) -> GovernedSqlRunner:
    return GovernedSqlRunner(ROLES[role], user="test", audit=AuditLog(tmp_path / "audit.jsonl"),
                             path=_warehouse())


@pytest.mark.requires_data
def test_manager_sees_only_their_state(tmp_path: Path) -> None:
    r = _runner("manager_tx", tmp_path)
    tx_sales = _direct("SELECT count(*) FROM store_sales JOIN customer_address "
                       "ON ss_addr_sk = ca_address_sk WHERE ca_state = 'TX'")[0][0]
    assert r.run("SELECT count(*) FROM store_sales").rows == [[tx_sales]]
    assert r.run("SELECT DISTINCT ca_state FROM customer_address").rows == [["TX"]]
    states = r.run("SELECT DISTINCT ca_state FROM catalog_sales JOIN customer_address "
                   "ON cs_bill_addr_sk = ca_address_sk").rows
    assert states == [["TX"]]


@pytest.mark.requires_data
def test_analyst_sees_all_rows_with_personal_data_masked(tmp_path: Path) -> None:
    r = _runner("analyst", tmp_path)
    total = _direct("SELECT count(*) FROM store_sales")[0][0]
    assert r.run("SELECT count(*) FROM store_sales").rows == [[total]]
    res = r.run("SELECT DISTINCT c_email_address, c_birth_year FROM customer")
    assert res.rows == [["***", None]]


@pytest.mark.requires_data
def test_admin_sees_personal_data(tmp_path: Path) -> None:
    res = _runner("admin", tmp_path).run(
        "SELECT count(*) FROM customer WHERE c_email_address LIKE '%@%'")
    assert res.rows[0][0] > 0


@pytest.mark.requires_data
def test_bypass_is_refused_and_everything_is_audited(tmp_path: Path) -> None:
    r = _runner("manager_tx", tmp_path)
    denied = r.run("SELECT count(*) FROM tpcds.main.store_sales")
    assert denied.error is not None and denied.error.startswith("access denied")
    r.run("SELECT count(*) FROM store_sales")
    log = r.audit.read()
    assert [(e["role"], e["ok"]) for e in log[-2:]] == [("manager_tx", False), ("manager_tx", True)]
    assert log[-2]["error"].startswith("access denied") and log[-1]["rows"] == 1


@pytest.mark.requires_data
def test_schema_index_reads_the_same_schema_through_a_governed_runner(tmp_path: Path) -> None:
    from analyst.tools.schema_index import SchemaIndex
    from analyst.tools.sql import SqlRunner

    plain = SchemaIndex(SqlRunner(_warehouse()))
    governed = SchemaIndex(_runner("manager_tx", tmp_path))
    assert {n: t.columns for n, t in plain.tables.items()} == \
        {n: t.columns for n, t in governed.tables.items()}
