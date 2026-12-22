"""Who may see which rows and columns: roles, row-level access and masking.

DuckDB has no row-level security, so it is built from what it does have. A
governed connection creates temporary views with the names of the restricted
tables; an unqualified name (and `main.<table>`) then resolves to the view,
so the model's SQL runs unchanged against what the role may see:

* rows: every table linked to a customer address keeps only rows whose
  address is in the role's states (rows with no address are dropped);
* columns: unless the role may see personal data, names, emails, logins,
  birth dates and street addresses are masked (text becomes '***', numbers
  NULL), keeping each column's name and type.

The real tables stay reachable only by naming the database, and through table
functions such as `query_table('...')`; `check_access` rejects both before a
query runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb

from analyst.tools.sql_check import _nodes, parse


@dataclass(frozen=True)
class Role:
    name: str
    states: tuple[str, ...] | None = None  # None: every state
    see_pii: bool = False


ROLES: dict[str, Role] = {
    "admin": Role("admin", states=None, see_pii=True),
    "analyst": Role("analyst"),  # every row, personal data masked
    "manager_tx": Role("manager_tx", states=("TX",)),
    "manager_ga": Role("manager_ga", states=("GA",)),
}

# Table -> column holding the customer address that decides row access.
ADDRESS_COLUMN: dict[str, str] = {
    "store_sales": "ss_addr_sk",
    "store_returns": "sr_addr_sk",
    "catalog_sales": "cs_bill_addr_sk",
    "catalog_returns": "cr_refunded_addr_sk",
    "web_sales": "ws_bill_addr_sk",
    "web_returns": "wr_refunded_addr_sk",
    "customer": "c_current_addr_sk",
    "customer_address": "ca_address_sk",
}

PII_COLUMNS: dict[str, tuple[str, ...]] = {
    "customer": ("c_salutation", "c_first_name", "c_last_name", "c_email_address", "c_login",
                 "c_birth_day", "c_birth_month", "c_birth_year"),
    "customer_address": ("ca_street_number", "ca_street_name", "ca_street_type",
                         "ca_suite_number", "ca_zip"),
}


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def view_sql(db: str, table: str, columns: list[tuple[str, str]], role: Role) -> str | None:
    """The temp view that replaces `table` for `role`, or None if nothing is restricted."""
    restrict_rows = role.states is not None and table in ADDRESS_COLUMN
    masked = set() if role.see_pii else set(PII_COLUMNS.get(table, ()))
    if not restrict_rows and not masked:
        return None
    select = []
    for name, dtype in columns:
        if name in masked:
            text = any(t in dtype.upper() for t in ("CHAR", "TEXT", "STRING"))
            select.append(f"{_quote('***') if text else 'NULL'}::{dtype} AS {name}")
        else:
            select.append(name)
    sql = f"SELECT {', '.join(select)} FROM {db}.main.{table}"
    if restrict_rows:
        assert role.states is not None
        states = ", ".join(_quote(s) for s in role.states)
        sql += (f" WHERE {ADDRESS_COLUMN[table]} IN (SELECT ca_address_sk FROM "
                f"{db}.main.customer_address WHERE ca_state IN ({states}))")
    return sql


def apply_role(con: duckdb.DuckDBPyConnection, role: Role) -> list[str]:
    """Create the role's temp views on this connection; returns the tables replaced."""
    db = con.execute("SELECT current_database()").fetchone()[0]  # type: ignore[index]
    rows = con.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_catalog = current_database() AND table_schema = 'main' "
        "ORDER BY table_name, ordinal_position").fetchall()
    tables: dict[str, list[tuple[str, str]]] = {}
    for table, column, dtype in rows:
        tables.setdefault(table, []).append((column, dtype))
    replaced = []
    for table in sorted(set(ADDRESS_COLUMN) | set(PII_COLUMNS)):
        if table in tables and (sql := view_sql(db, table, tables[table], role)):
            con.execute(f"CREATE OR REPLACE TEMP VIEW {table} AS {sql}")
            replaced.append(table)
    return replaced


def check_access(sql: str, database: str) -> str | None:
    """A reason to refuse the query, or None. Run before the query, on its syntax tree."""
    ast = parse(sql)
    if ast is None:
        return None  # not valid SQL: the database will report the error itself
    db = database.lower()
    for node in _nodes(ast):
        kind = node.get("type")
        if kind == "TABLE_FUNCTION":
            return "table functions are not allowed"
        if kind == "BASE_TABLE":
            catalog = (node.get("catalog_name") or "").lower()
            schema = (node.get("schema_name") or "").lower()
            if catalog or schema == db:
                return f"tables must be named without the database ('{db}')"
    return None


def describe(role: Role) -> dict[str, Any]:
    return {"role": role.name, "states": list(role.states) if role.states else "all",
            "personal_data": "visible" if role.see_pii else "masked"}
