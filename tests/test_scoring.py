"""Scoring rules: each one pinned with cases that should and should not count."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.scoring import (
    answer_correct,
    citations_valid,
    precision_recall_at_k,
    result_matches,
    score,
    summarize,
    value_in_answer,
    value_in_answer_lenient,
)

# --- SQL execution accuracy ----------------------------------------------------------

def test_same_result_with_different_column_names_and_order() -> None:
    gold_cols, gold = ["i_class", "returns"], [["musical", 58], ["dvd/vcr players", 54]]
    agent = [[54, "dvd/vcr players"], [58, "musical"]]  # columns swapped, rows swapped
    assert result_matches(gold_cols, gold, agent, ordered=False)
    assert not result_matches(gold_cols, gold, agent, ordered=True)


def test_extra_agent_columns_are_allowed() -> None:
    assert result_matches(["n"], [[5578]], [["2001", 5578, 12.5]], ordered=False)


def test_numbers_match_within_tolerance_but_not_beyond() -> None:
    assert result_matches(["rev"], [[93111654.81]], [[93111654.8123]], ordered=False)
    assert not result_matches(["rev"], [[93111654.81]], [[94000000.0]], ordered=False)


def test_row_count_must_match() -> None:
    gold = [["TX", 1], ["VA", 2]]
    assert not result_matches(["s", "n"], gold, [["TX", 1]], ordered=False)
    assert not result_matches(["s", "n"], gold, [], ordered=False)


def test_values_must_stay_together_in_rows() -> None:
    # Each column matches on its own, but the pairs are crossed.
    gold = [["TX", 10], ["VA", 20]]
    crossed = [["TX", 20], ["VA", 10]]
    assert not result_matches(["s", "n"], gold, crossed, ordered=False)


# --- answer accuracy -------------------------------------------------------------------

@pytest.mark.parametrize(
    ("value", "answer"),
    [
        (5578, "There were 5,578 store returns in 2001."),
        (93111654.81, "Revenue was $93,111,654.81."),
        (93111654.81, "Revenue was about 93111654.8 dollars."),  # rounded to 1 decimal
        (10.79, "Electronics made up 10.79% of web revenue."),
        (-1.69, "Revenue changed by -1.69% year over year."),
        ("musical", "The Musical class had the most returns."),
        ("TX", "Customers in TX returned the most."),
    ],
)
def test_value_found_in_answer(value: object, answer: str) -> None:
    assert value_in_answer(value, answer)


@pytest.mark.parametrize(
    ("value", "answer"),
    [
        (5578, "There were 5,579 returns."),
        (546, "Returns were 5460 that year."),
        ("TX", "Customers in TEXAS returned... (state code TXA)"),
        ("audio", "audiophile products"),
    ],
)
def test_value_not_found_in_answer(value: object, answer: str) -> None:
    assert not value_in_answer(value, answer)


def test_answer_needs_every_value_and_at_least_one() -> None:
    assert answer_correct([608, 546], "608 in 2001 and 546 in 2002")
    assert not answer_correct([608, 546], "608 in 2001")
    assert not answer_correct([], "anything")


# --- retrieval and citations -----------------------------------------------------------

def test_precision_and_recall_at_k() -> None:
    gold = {"a", "b", "c", "d"}
    p, r = precision_recall_at_k(["a", "x", "b", "y"], gold, k=10)
    assert p == 0.5 and r == 0.5
    assert precision_recall_at_k([], gold) == (0.0, 0.0)
    assert precision_recall_at_k(["a"], set()) == (None, None)  # no gold: not scored


def test_citations_must_come_from_retrieved_reviews() -> None:
    assert citations_valid(["a"], ["a", "b"])
    assert citations_valid([], [])
    assert not citations_valid(["z"], ["a", "b"])


def test_summary_rates_skip_questions_where_metric_does_not_apply() -> None:
    base = {"stop_reason": "answer", "llm_calls": 2, "recovered_calls": 0,
            "input_tokens": 10, "output_tokens": 5, "llm_seconds": 1.0, "latency_seconds": 1.5,
            "wall_seconds": 2.0}
    scores = [
        {**base, "id": "W1", "group": "warehouse", "sql_correct": True, "answer_correct": False},
        {**base, "id": "R1", "group": "reviews", "precision_at_10": 0.5},
    ]
    s = summarize(scores)
    assert s["all"]["sql_exec_accuracy"] == 1.0  # only W1 has a SQL gold
    assert s["all"]["precision_at_10"] == 0.5
    assert s["reviews"]["sql_exec_accuracy"] is None


# --- the built question set ------------------------------------------------------------

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def test_question_file_is_well_formed() -> None:
    qs = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    assert len(qs) == 50 and len({q["id"] for q in qs}) == 50
    for q in qs:
        assert q["group"] in {"warehouse", "reviews", "both"}
        if q["group"] != "reviews":
            assert q["gold_result"]["rows"] and q["answer_values"]
        if q["group"] != "warehouse":
            assert "gold_review_ids" in q


def test_numbers_inside_sql_do_not_count_as_the_answer() -> None:
    # The W05 false positive: the only "1" was LIMIT 1 in a proposed query.
    answer = "Let's try again:\n```sql\nSELECT d_qoy FROM date_dim LIMIT 1\n```"
    assert not answer_correct([1], answer)
    assert not answer_correct([1], "Run `SELECT 1` to check.")
    assert answer_correct([5578], "There were 5578 returns.\n```sql\nSELECT 9\n```")


def test_quarter_and_month_need_a_real_wording() -> None:
    q1 = [["Q1", "quarter 1", "first quarter"]]
    assert answer_correct([1], "Returns peaked in the first quarter.", q1)
    assert answer_correct([1], "Q1 had the most returns.", q1)
    assert not answer_correct([1], "We found 1 quarter with high returns: Q3.", q1)
    dec = [["December", "month 12"]]
    assert answer_correct([12], "December had the highest revenue.", dec)
    assert not answer_correct([12], "Revenue was 12% higher.", dec)


def test_questions_with_ties_inside_the_top_n_do_not_enforce_order() -> None:
    qs = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    tied = [q for q in qs if q.get("ties_within_top")]
    assert tied, "expected W17 and C06 to have ties inside their top 3"
    assert all(not q["ordered"] for q in tied)


def test_decimal_results_compare_as_numbers() -> None:
    # DuckDB returns SUM over DECIMAL columns as Decimal; 144685.70 must equal 144685.7.
    from decimal import Decimal

    gold = [["AAAAAAAAOODAAAAA", 144685.7]]
    agent = [["AAAAAAAAOODAAAAA", Decimal("144685.70")]]
    assert result_matches(["i_item_id", "revenue"], gold, agent, ordered=True)


def test_negative_change_may_be_stated_with_a_decrease_word() -> None:
    # W22: "decreased by 1.69%" is the gold -1.69.
    assert value_in_answer(-1.69, "Revenue decreased by 1.69% from 2001 to 2002.")
    assert value_in_answer(-1.69, "Revenue fell 1.69%.")
    assert value_in_answer(-1.69, "Revenue changed by -1.69%.")
    assert not value_in_answer(-1.69, "Revenue increased by 1.69%.")  # wrong direction


def test_negative_profit_may_be_stated_as_a_loss() -> None:
    # Held-out H13: the gold profit is -797870.59.
    assert value_in_answer(-797870.59, "Catalog Jewelry made a loss of $797,870.59 in 2002.")
    assert value_in_answer(-797870.59, "Profit was negative: 797,870.59.")
    assert not value_in_answer(-797870.59, "Catalog Jewelry earned $797,870.59 in 2002.")


# --- lenient scores --------------------------------------------------------------------


def test_lenient_answer_accepts_plurals_and_typos_in_phrases_only() -> None:
    lenient = value_in_answer_lenient
    # H23: "newborns" for the class newborn.
    assert not value_in_answer("newborn", "Newborns led with 42.")
    assert lenient("newborn", "Newborns led with 42.")
    # H24: the data's typo "ordred" corrected in the answer.
    label = "Not the product that was ordred"
    assert lenient(label, 'It was "Not the product that was ordered."')
    assert not lenient(label, "It was not the right size.")
    # A retyped item ID is wrong, not a typo (W24).
    assert not lenient("AAAAAAAAGDFAAAAA", "AAAAAAAAAGDFAAAAA had the most revenue.")
    # Numbers get no extra tolerance.
    assert not lenient(5578, "There were 5579 returns.")


def test_lenient_sql_accepts_a_ranking_without_its_count_column() -> None:
    q = {"id": "C01", "group": "both", "ordered": False, "answer_keys": ["i_class"],
         "answer_values": ["musical"],
         "gold_result": {"columns": ["i_class", "returns"], "rows": [["musical", 58]]}}
    trace = {"answer": "musical", "stop_reason": "answer", "llm_calls": 1, "recovered_calls": 0,
             "input_tokens": 0, "output_tokens": 0, "llm_seconds": 0, "latency_seconds": 0,
             "wall_seconds": 0, "retrieved_ids": [], "cited_ids": []}
    s = score(q, trace, {"columns": ["i_class"], "rows": [["musical"]]})
    assert s["sql_correct"] is False and s["sql_correct_lenient"] is True
    wrong = score(q, trace, {"columns": ["i_class"], "rows": [["audio"]]})
    assert wrong["sql_correct_lenient"] is False
