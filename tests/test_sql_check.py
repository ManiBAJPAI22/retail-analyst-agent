"""Join checks on generated SQL: the two silent-overcount mistakes, and no false alarms."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analyst.tools.sql_check import join_problems

PREFIXES = {
    "store_sales": "ss", "store_returns": "sr", "catalog_sales": "cs", "catalog_returns": "cr",
    "web_sales": "ws", "web_returns": "wr", "inventory": "inv", "date_dim": "d",
    "time_dim": "t", "item": "i", "customer": "c", "customer_address": "ca",
    "customer_demographics": "cd", "household_demographics": "hd", "income_band": "ib",
    "store": "s", "promotion": "p", "reason": "r", "ship_mode": "sm", "warehouse": "w",
    "call_center": "cc", "catalog_page": "cp", "web_page": "wp", "web_site": "web",
}
KEYS = {"item": "i_item_sk", "date_dim": "d_date_sk", "reason": "r_reason_sk"}
QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def check(sql: str) -> list[str]:
    return join_problems(sql, PREFIXES, KEYS)


# Queries the 7B model actually wrote (eval runs of 2026-12-21 and the demo).
DEMO = """SELECT i_class, COUNT(*) AS return_count FROM store_returns
JOIN store_sales ON sr_ticket_number = ss_ticket_number
JOIN item ON sr_item_sk = ss_item_sk
JOIN date_dim ON sr_returned_date_sk = d_date_sk
WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY i_class ORDER BY 2 DESC LIMIT 1"""
M08_2 = """SELECT COUNT(*) FROM store_returns
JOIN store_sales ON store_returns.sr_ticket_number = store_sales.ss_ticket_number
JOIN item ON store_sales.ss_item_sk = item.i_item_sk
JOIN date_dim ON store_returns.sr_returned_date_sk = date_dim.d_date_sk
WHERE item.i_class = 'televisions' AND date_dim.d_year = 2002"""


def test_demo_query_cross_joins_item() -> None:
    # Its "item" condition does tie each return to its sale line, so the
    # returns-to-sales pairing is right; the problem is item, joined to nothing.
    (problem,) = check(DEMO)
    assert "JOIN item uses no item column" in problem and "i_item_sk" in problem


def test_ticket_only_join_is_flagged_even_with_item_joined_correctly() -> None:
    (problem,) = check(M08_2)
    assert "without sr_item_sk = ss_item_sk" in problem
    assert "sr_ticket_number" not in problem.split("without")[1].split(",")[0]


def test_join_on_both_keys_is_fine() -> None:
    sql = M08_2.replace(
        "ON store_returns.sr_ticket_number = store_sales.ss_ticket_number",
        "ON sr_ticket_number = ss_ticket_number AND sr_item_sk = ss_item_sk")
    assert check(sql) == []


def test_second_key_in_where_clause_counts() -> None:
    sql = M08_2.replace("WHERE", "WHERE store_returns.sr_item_sk = store_sales.ss_item_sk AND")
    assert check(sql) == []


@pytest.mark.parametrize("ret,sale,a,b", [
    ("catalog_returns", "catalog_sales", "cr_order_number", "cs_order_number"),
    ("web_returns", "web_sales", "wr_order_number", "ws_order_number"),
])
def test_other_channels(ret: str, sale: str, a: str, b: str) -> None:
    sql = f"SELECT count(*) FROM {ret} JOIN {sale} ON {a} = {b}"
    (problem,) = check(sql)
    assert problem.startswith(f"{ret} is joined to {sale} without")


def test_aliased_cross_join_is_flagged() -> None:
    sql = ("SELECT count(*) FROM store_returns sr JOIN store_sales ss "
           "ON sr.sr_item_sk = ss.ss_item_sk AND sr.sr_ticket_number = ss.ss_ticket_number "
           "LEFT JOIN item i ON sr.sr_item_sk = ss.ss_item_sk")
    assert check(sql) == ["JOIN item uses no item column in its ON condition, so every row "
                          "is paired with every item row. Join item on its key i_item_sk."]


def test_self_join_with_aliases_is_fine() -> None:
    sql = ("SELECT count(*) FROM catalog_sales JOIN date_dim d1 ON cs_sold_date_sk = d1.d_date_sk "
           "JOIN date_dim d2 ON cs_ship_date_sk = d2.d_date_sk WHERE d2.d_year = 2001")
    assert check(sql) == []


def test_separate_subqueries_are_not_a_join() -> None:
    sql = ("SELECT (SELECT count(*) FROM store_returns) * 100.0 / "
           "(SELECT count(*) FROM store_sales) AS rate")
    assert check(sql) == []


@pytest.mark.parametrize("sql", ["SELEC nonsense", "SELECT 1",
                                 "SELECT * FROM store_returns JOIN reason USING (r_reason_sk)",
                                 "SELECT * FROM store_returns, store_sales WHERE 1 = 1"])
def test_unclear_queries_are_left_alone(sql: str) -> None:
    assert check(sql) == []


def test_no_gold_query_is_flagged() -> None:
    golds = [g for line in QUESTIONS.open() if (g := json.loads(line).get("gold_sql"))]
    assert len(golds) == 37  # the review-only questions have no SQL
    assert {g: check(g) for g in golds if check(g)} == {}
