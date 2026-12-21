"""Static checks on a generated query's joins, run before the query executes.

Two join mistakes give confidently wrong numbers instead of errors, so neither
the database nor the reviewer can catch them (docs/challenges.md, C11):

* a JOIN whose ON condition uses no column of the table being joined, such as
  ``JOIN item ON sr_item_sk = ss_item_sk``: every row pairs with every item;
* a returns table joined to its sales table on only one of the two keys
  (``sr_ticket_number = ss_ticket_number`` without the item key): each return
  is counted once per line on its ticket.

The query is parsed with DuckDB's own parser (``json_serialize_sql``), so each
JOIN is checked with exactly the tables on its two sides; tables in separate
subqueries are never treated as joined. Anything the checker does not
understand (a parse error, USING, comma joins, CTE names) is left alone: a
false alarm costs a retry, so the checks only fire when they are sure.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import duckdb

from analyst.tools.schema_docs import KEY_TARGETS

# returns table -> (sales table, [(returns column, sales column), ...]) that identify the sale
RETURN_SALE_KEYS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "store_returns": ("store_sales", [("sr_item_sk", "ss_item_sk"),
                                      ("sr_ticket_number", "ss_ticket_number")]),
    "catalog_returns": ("catalog_sales", [("cr_item_sk", "cs_item_sk"),
                                          ("cr_order_number", "cs_order_number")]),
    "web_returns": ("web_sales", [("wr_item_sk", "ws_item_sk"),
                                  ("wr_order_number", "ws_order_number")]),
}


# table -> its key column, e.g. item -> i_item_sk
TABLE_KEYS: dict[str, str] = dict(
    tuple(target.split(".", 1)) for target in KEY_TARGETS.values()  # type: ignore[misc]
)


def parse(sql: str) -> dict[str, Any] | None:
    con = duckdb.connect(":memory:")
    try:
        raw = con.execute("SELECT json_serialize_sql(?)", [sql]).fetchall()[0][0]
    finally:
        con.close()
    ast: dict[str, Any] = json.loads(raw)
    return None if ast.get("error") else ast


def _nodes(n: Any) -> Iterator[dict[str, Any]]:
    if isinstance(n, dict):
        yield n
        for v in n.values():
            yield from _nodes(v)
    elif isinstance(n, list):
        for v in n:
            yield from _nodes(v)


def _side_tables(n: dict[str, Any]) -> list[tuple[str, str]]:
    """(table, alias) for base tables on one side of a join, not inside subqueries."""
    if n.get("type") == "BASE_TABLE":
        name = n["table_name"].lower()
        return [(name, (n.get("alias") or name).lower())]
    if n.get("type") == "JOIN":
        return _side_tables(n["left"]) + _side_tables(n["right"])
    return []


def _columns(n: Any) -> list[list[str]]:
    return [[p.lower() for p in c["column_names"]] for c in _nodes(n)
            if c.get("type") == "COLUMN_REF"]


def _owner(col: list[str], tables: list[tuple[str, str]], prefixes: dict[str, str]) -> str | None:
    """Which of these tables a column reference belongs to, if that is certain."""
    if len(col) >= 2:
        return next((t for t, alias in tables if col[-2] in (alias, t)), None)
    prefix = col[-1].split("_", 1)[0]
    return next((t for t, _ in tables if prefixes.get(t) == prefix), None)


def _equalities(n: Any) -> set[frozenset[str]]:
    pairs = set()
    for e in _nodes(n):
        if e.get("type") == "COMPARE_EQUAL":
            sides = (e.get("left"), e.get("right"))
            cols = [c for c in sides if c and c.get("type") == "COLUMN_REF"]
            if len(cols) == 2:
                pairs.add(frozenset(c["column_names"][-1].lower() for c in cols))
    return pairs


def join_problems(
    sql: str, prefixes: dict[str, str], keys: dict[str, str] = TABLE_KEYS
) -> list[str]:
    """Problems with the joins of one query; empty when there are none or it is unclear.

    prefixes: table -> column prefix ("item" -> "i"); keys: table -> key column.
    """
    ast = parse(sql)
    if ast is None:
        return []
    equalities = _equalities(ast)  # anywhere in the query, so WHERE-clause keys count
    problems: list[str] = []
    for j in _nodes(ast):
        if j.get("type") != "JOIN" or not j.get("condition") or j.get("using_columns"):
            continue
        left, right = _side_tables(j["left"]), _side_tables(j["right"])
        cond_cols = _columns(j["condition"])
        # 1. The joined table must appear in its own ON condition.
        if len(right) == 1 and right[0][0] in prefixes:
            table = right[0][0]
            if not any(_owner(c, right, prefixes) == table for c in cond_cols):
                key = keys.get(table)
                hint = f" Join {table} on its key {key}." if key else ""
                problems.append(f"JOIN {table} uses no {table} column in its ON condition, "
                                f"so every row is paired with every {table} row.{hint}")
        # 2. A returns table joined to its sales table needs both keys of the sale.
        lt, rt = {t for t, _ in left}, {t for t, _ in right}
        for ret, (sale, pairs) in RETURN_SALE_KEYS.items():
            if (ret in lt and sale in rt) or (sale in lt and ret in rt):
                missing = [f"{a} = {b}" for a, b in pairs if frozenset((a, b)) not in equalities]
                if missing:
                    need = " AND ".join(f"{a} = {b}" for a, b in pairs)
                    problems.append(
                        f"{ret} is joined to {sale} without {' and '.join(missing)}, so each "
                        f"return is matched to every line of its {sale.split('_')[0]} "
                        f"transaction and counted several times. {ret} already has the "
                        f"item, customer and date keys: join {sale} only if you "
                        f"need a column from it, and then on {need}.")
    return list(dict.fromkeys(problems))
