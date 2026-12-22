"""Planner parsing and checks, and the graph's routing, with a scripted model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest

from analyst.agents.graph import MultiAgent
from analyst.agents.planner import Plan, Planner, fallback_plan, parse_plan_json
from analyst.agents.researcher import Research
from analyst.llm.client import ChatResult, Usage
from analyst.retrieval.search import Filters, Hit
from analyst.tools.schema_index import SchemaContext
from analyst.tools.sql import SqlRunner

ITEM_VALUES = [("Electronics", "audio"), ("Electronics", "musical"), ("Home", "bedding")]


def _turn(content: str) -> ChatResult:
    return ChatResult(content, [], "stop", Usage(30, 10), "scripted", 0.2)


class ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> ChatResult:
        self.seen.append(list(messages))
        return _turn(self.replies[len(self.seen) - 1])


def _plan_json(**kw: Any) -> str:
    base = {"needs_sql": False, "sql_question": None, "needs_reviews": False,
            "review_query": None, "tpcds_category": None, "tpcds_class": None,
            "min_rating": None, "max_rating": None, "review_class_from_sql": False}
    return "```json\n" + json.dumps({**base, **kw}) + "\n```"


# --- planner ---------------------------------------------------------------------------


def test_parse_plan_json_tolerates_fences_and_comments() -> None:
    text = 'Plan:\n```json\n{"needs_sql": true, // figures\n "needs_reviews": false}\n```'
    assert parse_plan_json(text) == {"needs_sql": True, "needs_reviews": False}
    assert parse_plan_json("no json here") is None


def test_invalid_class_is_dropped_and_named_class_fills_in() -> None:
    llm = ScriptedLLM([_plan_json(needs_reviews=True, review_query="soft", tpcds_class="pillows")])
    plan, _ = Planner(llm, ITEM_VALUES).plan("What do customers say about bedding?", ["bedding"])  # type: ignore[arg-type]
    assert plan.tpcds_class == "bedding" and plan.tpcds_category == "Home"


def test_class_from_sql_clears_the_class_filter() -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True, tpcds_class="audio",
                                  review_class_from_sql=True)])
    plan, _ = Planner(llm, ITEM_VALUES).plan("Which class ... and what do customers say?", [])  # type: ignore[arg-type]
    assert plan.review_class_from_sql and plan.tpcds_class is None


def test_unparseable_plan_falls_back_to_keywords() -> None:
    llm = ScriptedLLM(["I would query the database."])
    q = "How many audio returns in 2002, and what do customers complain about?"
    plan, _ = Planner(llm, ITEM_VALUES).plan(q, ["audio"])  # type: ignore[arg-type]
    assert plan.fallback and plan.needs_sql and plan.needs_reviews
    assert plan.max_rating == 2 and plan.tpcds_class == "audio"


def test_fallback_for_a_pure_review_question() -> None:
    plan = fallback_plan("What do happy customers say about portable speakers?")
    assert plan.needs_reviews and not plan.needs_sql and plan.min_rating == 4


# --- graph routing -----------------------------------------------------------------------


class FakeSchema:
    item_values = ITEM_VALUES
    prefixes: ClassVar[dict[str, str]] = {}

    def link_values(self, question: str) -> list[str]:
        return [f"'{c}' is a value of item.i_class (in i_category '{k}')."
                for k, c in ITEM_VALUES if c in question.lower()]

    def retrieve(self, question: str) -> SchemaContext:
        return SchemaContext(tables=["sales"], text="TABLE sales\n  i_class: class\n  n: returns")


class FakeResearcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str | None, str | None]] = []

    def research(self, plan: Plan, tpcds_class: str | None = None,
                 tpcds_category: str | None = None) -> Research:
        cls = tpcds_class or plan.tpcds_class
        self.calls.append((cls, plan.review_query))
        hits = [] if cls == "musical" else [Hit("ELEC-aaaaaaaaaaaa", 1.0, {"text": "broke",
                                                                          "rating": 1.0})]
        return Research(query=plan.review_query or "", filters=Filters(tpcds_class=cls), hits=hits)


@pytest.fixture
def sql(tmp_path: Path) -> SqlRunner:
    db = tmp_path / "w.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE sales AS SELECT * FROM (VALUES ('musical', 58), ('audio', 45)) t(i_class, n)"
    )
    con.close()
    return SqlRunner(db)


def _agent(llm: ScriptedLLM, sql: SqlRunner) -> tuple[MultiAgent, FakeResearcher]:
    researcher = FakeResearcher()
    agent = MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=researcher)  # type: ignore[arg-type]
    return agent, researcher


def test_warehouse_question_skips_review_search(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True, sql_question="top class?"),
                       "```sql\nSELECT i_class FROM sales ORDER BY n DESC LIMIT 1\n```",
                       "musical had the most returns."])
    agent, researcher = _agent(llm, sql)
    trace = agent.run("Which class had the most returns?")
    assert researcher.calls == [] and trace.retrieved_ids == []
    assert trace.answer.startswith("musical") and "```sql" in trace.answer
    assert trace.llm_calls == 3


def test_review_question_skips_sql(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_reviews=True, review_query="battery", tpcds_class="audio"),
                       "Customers report batteries failing [ELEC-aaaaaaaaaaaa]."])
    agent, researcher = _agent(llm, sql)
    trace = agent.run("What do customers say about audio battery life?")
    assert trace.sql_runs == [] and researcher.calls == [("audio", "battery")]
    assert trace.cited_ids == ["ELEC-aaaaaaaaaaaa"]
    assert "ELEC-aaaaaaaaaaaa" in llm.seen[1][-1]["content"]  # the answer step saw the review


def test_combined_question_searches_the_class_the_sql_found(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True, review_query="complaints",
                                  review_class_from_sql=True),
                       "```sql\nSELECT i_class, n FROM sales ORDER BY n DESC LIMIT 1\n```",
                       "musical had 58 returns; there is no review evidence for it."])
    agent, researcher = _agent(llm, sql)
    trace = agent.run("Which class had the most returns, and what do customers complain about?")
    assert researcher.calls == [("musical", "complaints")]
    answer_prompt = llm.seen[2][-1]["content"]
    assert "(class: musical)" in answer_prompt and "(none found)" in answer_prompt
    assert trace.retrieved_ids == []


def test_plan_step_is_recorded_with_fallback_flag(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["not json", "```sql\nSELECT 1\n```", "1."])
    agent, _ = _agent(llm, sql)
    trace = agent.run("How many returns in 2002?")
    assert trace.steps[0].tool == "plan" and trace.steps[0].ok is False


def test_planner_never_rewrites_the_data_question_and_rejects_sql_as_a_query() -> None:
    # Seen in the first smoke run: the 7B put invented SQL into the plan.
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True,
                                  review_query="SELECT x FROM sales WHERE y GROUP BY z")])
    q = "How many audio returns in 2002, and what do customers say?"
    plan, _ = Planner(llm, ITEM_VALUES).plan(q, ["audio"])  # type: ignore[arg-type]
    assert plan.sql_question == q and plan.review_query == q


def test_named_class_wins_over_class_from_sql() -> None:
    # Seen in the first smoke run: R01 names "audio" but the plan asked to take the
    # class from SQL, which cleared the filter and skipped the search.
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True, review_class_from_sql=True)])
    plan, _ = Planner(llm, ITEM_VALUES).plan("What do customers say about audio?", ["audio"])  # type: ignore[arg-type]
    assert not plan.review_class_from_sql and plan.tpcds_class == "audio"


@pytest.mark.parametrize(("min_r", "max_r", "kept"),
                         [(2, None, (None, None)), (4, None, (4, None)), (None, 2, (None, 2)),
                          (None, 5, (None, None))])
def test_only_meaningful_rating_filters_are_kept(min_r: Any, max_r: Any, kept: tuple) -> None:
    llm = ScriptedLLM([_plan_json(needs_reviews=True, min_rating=min_r, max_rating=max_r)])
    plan, _ = Planner(llm, ITEM_VALUES).plan("What do customers say?", [])  # type: ignore[arg-type]
    assert (plan.min_rating, plan.max_rating) == kept


def test_analyst_is_told_when_it_repeats_a_failing_query(sql: SqlRunner) -> None:
    from analyst.agents.sql_analyst import SqlAnalyst

    bad = "```sql\nSELECT nope FROM sales\n```"
    llm = ScriptedLLM([bad, bad, "```sql\nSELECT count(*) FROM sales\n```"])
    a = SqlAnalyst(llm, sql=sql, schema=FakeSchema()).analyze("q")  # type: ignore[arg-type]
    assert "same query" in llm.seen[2][-1]["content"] and a.final is not None


# --- data part of combined questions (sentences not in the evaluation set) -------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many blenders were sold in 1999, and what do buyers say about the noise?",
         "How many blenders were sold in 1999?"),
        ("What was web revenue between 2000 and 2001, and why do customers return kettles?",
         "What was web revenue between 2000 and 2001?"),  # "and" inside the data part
        ("Which state bought the most rugs and how do reviewers describe the colours?",
         "Which state bought the most rugs?"),  # no comma
        ("Top 5 promotions by revenue in 2002, and do customers praise the discounts?",
         "Top 5 promotions by revenue in 2002?"),
    ],
)
def test_data_part_keeps_only_the_figures_clause(question: str, expected: str) -> None:
    from analyst.agents.planner import data_part

    assert data_part(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "How many store and web returns were there in 2002?",  # "and" without a review clause
        "What do customers say about TV remotes?",  # review-only: nothing to split
        "Compare sales of audio and televisions in 2001 and 2002.",
    ],
)
def test_data_part_leaves_other_questions_unchanged(question: str) -> None:
    from analyst.agents.planner import data_part

    assert data_part(question) == question


def test_combined_question_sends_only_the_data_part_to_the_analyst(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True, tpcds_class="audio"),
                       "```sql\nSELECT n FROM sales WHERE i_class = 'audio'\n```",
                       "45 returns [ELEC-aaaaaaaaaaaa]."])
    agent, _ = _agent(llm, sql)
    agent.run("How many audio returns in 2002, and what do customers complain about?")
    sql_prompt = llm.seen[1][-1]["content"]
    assert sql_prompt == "How many audio returns in 2002?"


def test_linked_class_outside_review_categories_is_ignored() -> None:
    # Held-out H25 (2026-12-22): "Women's products" links the class 'womens'
    # (category Women, no reviews); the planner raised KeyError on it.
    values = [*ITEM_VALUES, ("Women", "womens")]
    llm = ScriptedLLM([_plan_json(needs_sql=True)])
    q = "How many web sales line items of Women's products were there in 2000?"
    plan, _ = Planner(llm, values).plan(q, ["womens"])  # type: ignore[arg-type]
    assert plan.needs_sql and plan.tpcds_class is None and plan.tpcds_category is None


def test_sql_analyst_can_use_its_own_model(sql: SqlRunner) -> None:
    main, sql_model = ScriptedLLM([]), ScriptedLLM([])
    agent = MultiAgent(main, sql=sql, schema=FakeSchema(), researcher=FakeResearcher(),  # type: ignore[arg-type]
                       sql_llm=sql_model)  # type: ignore[arg-type]
    assert agent.analyst.llm is sql_model and agent.planner.llm is main


def test_with_reviews_off_the_data_part_is_answered_and_review_search_skipped(
        sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True, needs_reviews=True, review_query="complaints",
                                  review_class_from_sql=True),
                       "```sql\nSELECT i_class, n FROM sales ORDER BY n DESC LIMIT 1\n```",
                       "musical had 58 returns. Review search is not available here."])
    researcher = FakeResearcher()
    agent = MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=researcher,  # type: ignore[arg-type]
                       reviews_enabled=False)
    q = "Which class had the most returns, and what do customers complain about?"
    trace = agent.run(q)
    assert researcher.calls == [] and trace.retrieved_ids == []
    assert llm.seen[1][-1]["content"] == "Which class had the most returns?"  # data part only
    assert "not available in this hosted demo" in llm.seen[2][-1]["content"]


def test_answer_contradicting_the_result_twice_is_built_from_the_result(sql: SqlRunner) -> None:
    # The demo (2026-12-23): right SQL, prose saying the data showed nothing, twice.
    wrong = ("The Electronics class had no store return records in 2002. The query result "
             "shows the musical class had 58 returns.")
    llm = ScriptedLLM([_plan_json(needs_sql=True),
                       "```sql\nSELECT i_class, n FROM sales ORDER BY n DESC LIMIT 1\n```",
                       wrong, wrong])
    agent = MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=FakeResearcher(),  # type: ignore[arg-type]
                       reviewer=True)
    trace = agent.run("Which Electronics class had the most store return records in 2002?")
    rewrite_prompt = llm.seen[3][-1]["content"]
    assert "The query result answers the question: musical, n 58" in rewrite_prompt
    assert trace.answer.startswith("From the query result: musical, n 58.")
    assert "built from the result itself" in trace.answer
    assert trace.notes["answer_from_result"] is True


def test_rewrite_that_fixes_the_answer_is_kept(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True),
                       "```sql\nSELECT i_class, n FROM sales ORDER BY n DESC LIMIT 1\n```",
                       "The Electronics class had no store return records in 2002.",
                       "The Electronics class with the most store return records in 2002 was "
                       "musical, with 58."])
    agent = MultiAgent(llm, sql=sql, schema=FakeSchema(), researcher=FakeResearcher(),  # type: ignore[arg-type]
                       reviewer=True)
    trace = agent.run("Which Electronics class had the most store return records in 2002?")
    assert trace.answer.startswith("The Electronics class with the most store return records")
    assert "answer_from_result" not in trace.notes


def test_answer_step_sees_the_query_that_produced_the_result(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_plan_json(needs_sql=True),
                       "```sql\nSELECT i_class, n FROM sales ORDER BY n DESC LIMIT 1\n```",
                       "musical had the most, with 58."])
    agent, _ = _agent(llm, sql)
    agent.run("Which class had the most returns?")
    prompt = llm.seen[2][-1]["content"]
    shown = prompt.split("left out):\n")[1].split("\n")[0]
    assert shown == "SELECT i_class, n FROM sales"  # filters kept, ORDER BY and LIMIT dropped
    assert prompt.index("Query that produced") < prompt.index("Query result:")
