"""Training-data builder: the checks that keep eval questions and bad SQL out."""

from __future__ import annotations

from decimal import Decimal

from training.build_sql_dataset import jaccard, norm_result, tables_in, tokens


def test_tables_in_ignores_cte_names_and_finds_subquery_tables() -> None:
    sql = ("WITH y AS (SELECT d_year, count(*) AS v FROM store_returns JOIN date_dim "
           "ON sr_returned_date_sk = d_date_sk GROUP BY 1) SELECT (SELECT v FROM y) / "
           "(SELECT count(*) FROM store_sales)")
    assert tables_in(sql) == {"store_returns", "date_dim", "store_sales"}


def test_results_compare_across_number_types() -> None:
    assert norm_result([[Decimal("144685.70")]]) == norm_result([[144685.7]])
    assert norm_result([["TX", 401]]) != norm_result([["TX", 400]])


def test_similar_wording_is_detected() -> None:
    a = tokens("How many units were sold through the catalog in 2001?")
    b = tokens("How many units did we sell through the catalog in 2001?")
    c = tokens("Which 3 Men classes had the most web returns in 1999?")
    assert jaccard(a, b) >= 0.6 > jaccard(a, c)
