"""Reviewer checks, using the failures seen in the evaluation runs, and the revision loop."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from analyst.agents.graph import UNVERIFIED_NOTE, MultiAgent
from analyst.agents.reviewer import (
    repair_copied_labels,
    review_answer,
    strip_invalid_citations,
)
from analyst.tools.sql import SqlRunner
from tests.test_planner_graph import FakeResearcher, FakeSchema, ScriptedLLM, _plan_json

REVIEWS = {"ELEC-40529f3eee61": "Great picture, about 55 inches and bright."}


# --- the checks, on failures seen in real runs -----------------------------------------


def test_f3_example_id_cited_with_no_reviews() -> None:
    r = review_answer("Customers complained [ELEC-0123456789ab].", "q", [["musical", 58]], {})
    assert r.invalid_citations == ["ELEC-0123456789ab"]


def test_f4_miscopied_id() -> None:
    r = review_answer("Praised for picture [ELEC-60a29f3eee61].", "q", None, REVIEWS)
    assert r.invalid_citations == ["ELEC-60a29f3eee61"]


def test_w21_answer_names_a_different_state_than_the_result() -> None:
    r = review_answer("Customers from California (CA) had the most returns.", "q", [["TX"]], {})
    assert r.missing_labels == ["TX"]


def test_c01_answer_omits_the_class_the_query_found() -> None:
    r = review_answer("The top class had 58 returns. No review evidence.", "q",
                      [["musical", 58]], {})
    assert r.missing_labels == ["musical"]


def test_numbers_not_in_the_evidence_are_flagged() -> None:
    r = review_answer("TX had $2,549,896.22 in revenue.", "q", [["TX", 1628946.98]], {})
    assert r.unsupported_numbers == ["$2,549,896.22"]


# --- things that must not be flagged ---------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "In 2002, the top 3 classes started with musical.",  # year, small ints
        "musical had 58 returns, 1. musical 2. audio",
        "Revenue decreased by 1.69% (-1.69 change) for musical.",  # sign stated in words
        "A buyer says the TV is about 55 inches [ELEC-40529f3eee61]. musical",  # review number
        "musical: 58 returns.\n```sql\nSELECT 123456 FROM t\n```",  # numbers in SQL ignored
    ],
)
def test_supported_answers_pass(answer: str) -> None:
    rows = [["musical", 58, -1.69]]  # one label, named by every answer above
    r = review_answer(answer, "Top 3 classes by returns in 2002?", rows, REVIEWS)
    assert r.ok, r.issues


def test_numbers_glued_to_units_in_reviews_count_as_evidence() -> None:
    # Dry run on real answers: R01 said "die within 15 minutes"; the review wrote "15min".
    reviews = {"ELEC-ff3ac0a12319": "when charged it would die within 15min."}
    answer = "One says the earbuds die within 15 minutes [ELEC-ff3ac0a12319]."
    assert review_answer(answer, "q", None, reviews).ok


def test_labels_are_not_required_for_large_results() -> None:
    rows = [[f"item{i}", i] for i in range(20)]
    assert review_answer("Twenty items.", "q", rows, {}).missing_labels == []


def test_strip_invalid_citations_removes_brackets_and_ids() -> None:
    text = "Good picture [ELEC-60a29f3eee61] and sound [ELEC-40529f3eee61]."
    out = strip_invalid_citations(text, ["ELEC-60a29f3eee61"])
    assert out == "Good picture and sound [ELEC-40529f3eee61]."


# --- the revision loop -----------------------------------------------------------------


@pytest.fixture
def sql(tmp_path: Path) -> SqlRunner:
    db = tmp_path / "w.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE sales AS SELECT * FROM (VALUES ('TX', 401)) t(ca_state, n)")
    con.close()
    return SqlRunner(db)


def _agent(llm: ScriptedLLM, sql: SqlRunner) -> MultiAgent:
    return MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=FakeResearcher(),  # type: ignore[arg-type]
                      reviewer=True)


def _warehouse_turns(*answers: str) -> list[str]:
    return [_plan_json(needs_sql=True), "```sql\nSELECT ca_state, n FROM sales\n```", *answers]


def test_flagged_answer_is_rewritten_once_and_passes(sql: SqlRunner) -> None:
    llm = ScriptedLLM(_warehouse_turns("California had the most returns.",
                                       "TX had the most returns (401)."))
    trace = _agent(llm, sql).run("Which state had the most returns?")
    assert trace.answer.startswith("TX had the most returns (401).")
    assert trace.notes == {"review_initial_ok": False, "review_final_ok": True, "review_rounds": 2}
    revision_prompt = llm.seen[-1][-1]["content"]
    assert "does not name 'TX'" in revision_prompt and "California" in revision_prompt


def test_wrong_label_twice_is_answered_from_the_result(sql: SqlRunner) -> None:
    llm = ScriptedLLM(_warehouse_turns("California [ELEC-0123456789ab].",
                                       "California again [ELEC-0123456789ab]."))
    trace = _agent(llm, sql).run("Which state had the most returns?")
    assert "ELEC-0123456789ab" not in trace.answer and "California" not in trace.answer
    assert trace.answer.startswith("From the query result: TX, n 401.")
    assert trace.notes["answer_from_result"] is True and trace.llm_calls == 4


def test_unsupported_number_twice_gets_a_visible_note(sql: SqlRunner) -> None:
    # The label is right, so the prose is kept; the invented number is flagged instead.
    llm = ScriptedLLM(_warehouse_turns("TX had the most returns (999).",
                                       "TX had the most returns, 999 of them."))
    trace = _agent(llm, sql).run("Which state had the most returns?")
    assert trace.answer.startswith("TX had the most returns") and UNVERIFIED_NOTE in trace.answer
    assert trace.notes["review_final_ok"] is False and "answer_from_result" not in trace.notes


def test_good_first_answer_is_not_rewritten(sql: SqlRunner) -> None:
    llm = ScriptedLLM(_warehouse_turns("TX had the most returns (401)."))
    trace = _agent(llm, sql).run("Which state had the most returns?")
    assert trace.llm_calls == 3 and trace.notes["review_rounds"] == 1


def test_without_the_reviewer_the_graph_is_unchanged(sql: SqlRunner) -> None:
    llm = ScriptedLLM(_warehouse_turns("California had the most returns."))
    agent = MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=FakeResearcher())  # type: ignore[arg-type]
    trace = agent.run("Which state had the most returns?")
    assert trace.answer.startswith("California") and trace.notes == {}


def test_first_answer_prompt_is_identical_with_and_without_reviewer(sql: SqlRunner) -> None:
    # Keeps the ablation clean: unflagged questions replay from the cache.
    a, b = (ScriptedLLM(_warehouse_turns("TX had 401.")) for _ in range(2))
    MultiAgent(a, sql=sql, schema=FakeSchema(), researcher=FakeResearcher()).run("q")  # type: ignore[arg-type]
    _agent(b, sql).run("q")
    assert a.seen == b.seen



# --- copy repair for opaque result values (finding F6) ---------------------------------

W24_ROWS = [["AAAAAAAAFLDAAAAA", 154239.13], ["AAAAAAAAKEAAAAAA", 150658.14],
            ["AAAAAAAAGDFAAAAA", 146688.18]]


def test_w24_extra_character_is_repaired() -> None:
    # The real W24 answer (2026-12-21 full run) doubled an A in the third ID.
    answer = "3. AAAAAAAAAGDFAAAAA with a revenue of $146,688.18"
    fixed, repairs = repair_copied_labels(answer, W24_ROWS)
    assert fixed == "3. AAAAAAAAGDFAAAAA with a revenue of $146,688.18"
    assert repairs == ["AAAAAAAAAGDFAAAAA -> AAAAAAAAGDFAAAAA"]


def test_dropped_and_changed_characters_are_repaired() -> None:
    fixed, _ = repair_copied_labels("AAAAAAAFLDAAAAA and AAAAAAAAKEAAAAAB", W24_ROWS)
    assert fixed == "AAAAAAAAFLDAAAAA and AAAAAAAAKEAAAAAA"


def test_exact_ambiguous_and_distant_tokens_are_left_alone() -> None:
    rows = [["AAAAAAAABAAAAAAA", 1], ["AAAAAAAACAAAAAAA", 2]]
    answer = "AAAAAAAABAAAAAAA, AAAAAAAADAAAAAAA and ZZZZZZZZZZZZZZZZ"
    # The second token is one edit from both values: ambiguous, so not touched.
    assert repair_copied_labels(answer, rows) == (answer, [])


def test_short_tokens_are_never_touched() -> None:
    rows = [["televisions", 10], ["portable", 4]]
    answer = "Televison returns rose; portabel ones fell."
    assert repair_copied_labels(answer, rows) == (answer, [])
    assert repair_copied_labels("anything", None) == ("anything", [])


def test_case_only_difference_is_not_a_repair() -> None:
    # W04 (2026-12-21): "Televisions" at the start of a sentence was lowercased.
    rows = [["televisions", 52]]
    answer = "Televisions had 52 return records."
    assert repair_copied_labels(answer, rows) == (answer, [])


# --- answers that deny data the query returned (the demo, 2026-12-23) ------------------


def test_demo_answer_that_denies_the_result_is_flagged() -> None:
    answer = ("The Electronics class had no store return records in 2002. The query result "
              "shows that the musical class had 58 returns, which indicates that the "
              "Electronics class had none based on the provided information.")
    r = review_answer(answer, "Which Electronics class had the most store return records in 2002?",
                      [["musical", 58]], {})
    assert not r.ok and r.denials == ["had no store return records in 2002"]


def test_saying_there_are_no_reviews_is_not_a_denial() -> None:
    answer = "musical had 58 returns. There is no review evidence about complaints for it."
    assert review_answer(answer, "q", [["musical", 58]], {}).denials == []


def test_no_returns_is_fine_when_the_result_is_zero() -> None:
    assert review_answer("There were no catalog returns of tables in 2001.", "q",
                         [[0]], {}).ok


def test_correct_answer_is_not_flagged() -> None:
    answer = "The Electronics class with the most store returns in 2002 was musical, with 58."
    assert review_answer(answer, "q", [["musical", 58]], {}).ok


def test_fallback_keeps_review_sentences_but_not_data_claims_about_customers() -> None:
    from analyst.agents.reviewer import review_sentences

    text = ("In 2002, customers with a 2-year degree brought in the most catalog revenue. "
            "Reviewers complain that the remote stops working [ELEC-0123456789ab]. "
            "Note: the reviewer could not verify every statement.")
    assert review_sentences(text) == [
        "Reviewers complain that the remote stops working [ELEC-0123456789ab]."]


# --- refinements after finding F11 ------------------------------------------------------


def test_query_shown_to_the_answer_writer_drops_order_and_limit_only() -> None:
    from analyst.agents.reviewer import without_order_and_limit

    sql = ("SELECT d_qoy AS quarter, sum(ws_net_paid) AS revenue FROM web_sales "
           "JOIN date_dim ON ws_sold_date_sk = d_date_sk WHERE d_year = 2002 "
           "GROUP BY 1 ORDER BY revenue DESC LIMIT 1;")
    assert without_order_and_limit(sql).endswith("WHERE d_year = 2002 GROUP BY 1")
    nested = "SELECT * FROM (SELECT a FROM t ORDER BY a LIMIT 3) s WHERE a > 1 LIMIT 1"
    assert without_order_and_limit(nested) == \
        "SELECT * FROM (SELECT a FROM t ORDER BY a LIMIT 3) s WHERE a > 1"
    assert without_order_and_limit("SELECT 'ORDER BY x' AS s") == "SELECT 'ORDER BY x' AS s"


def test_wrong_quarter_is_flagged_and_right_forms_pass() -> None:
    cols, rows = ["quarter", "revenue"], [[4, 14873100.03]]
    bad = review_answer("In the first quarter (Q1) of 2002, web revenue was highest at "
                        "$14,873,100.03.", "q", rows, {}, cols)
    assert not bad.ok and bad.missing_labels == ["quarter 4"]
    for good in ("The fourth quarter had the most, $14,873,100.03.",
                 "Q4 led with $14,873,100.03.", "Quarter 4: $14,873,100.03."):
        assert review_answer(good, "q", rows, {}, cols).ok, good


def test_month_must_be_named() -> None:
    cols, rows = ["d_moy", "revenue"], [[12, 5.5]]
    assert review_answer("December had the most, 5.5.", "q", rows, {}, cols).ok
    assert not review_answer("January had the most, 5.5.", "q", rows, {}, cols).ok


def test_summary_names_periods_in_words() -> None:
    from analyst.agents.reviewer import result_summary

    assert result_summary(["d_qoy", "revenue"], [[4, 14873100.03]]) == \
        "quarter 4, revenue 14,873,100.03"
