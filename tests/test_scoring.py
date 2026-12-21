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
    summarize,
    value_in_answer,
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
