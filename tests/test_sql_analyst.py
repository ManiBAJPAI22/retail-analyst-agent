"""SQL analyst: SQL extraction, retry loop, answer step; schema retrieval on real data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest

from analyst.agents.sql_analyst import SqlAnalyst, SqlAnalystAgent, extract_sql
from analyst.llm.client import ChatResult, Usage
from analyst.tools.schema_index import SchemaContext
from analyst.tools.sql import SqlRunner


def _turn(content: str) -> ChatResult:
    return ChatResult(content, [], "stop", Usage(40, 10), "scripted", 0.25)


class ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> ChatResult:
        self.seen.append(list(messages))
        return _turn(self.replies[len(self.seen) - 1])


class FixedSchema:
    prefixes: ClassVar[dict[str, str]] = {}

    def retrieve(self, question: str) -> SchemaContext:
        return SchemaContext(tables=["t"], text="TABLE t\n  n: a number")


@pytest.fixture
def sql(tmp_path: Path) -> SqlRunner:
    db = tmp_path / "w.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE t AS SELECT range AS n, 'Home' AS cat FROM range(10)")
    con.close()
    return SqlRunner(db)


def _analyst(llm: ScriptedLLM, sql: SqlRunner, retries: int = 3) -> SqlAnalyst:
    return SqlAnalyst(llm, sql=sql, schema=FixedSchema(), max_retries=retries)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("Here:\n```\nWITH a AS (SELECT 1) SELECT * FROM a\n```",
         "WITH a AS (SELECT 1) SELECT * FROM a"),
        ("SELECT count(*) FROM t", "SELECT count(*) FROM t"),
        ("I think you should count the rows.", None),
        ("```sql\n```", None),
    ],
)
def test_extract_sql(text: str, expected: str | None) -> None:
    assert extract_sql(text) == expected


def test_error_is_fed_back_and_corrected(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["```sql\nSELECT missing FROM t\n```", "```sql\nSELECT count(*) FROM t\n```"])
    a = _analyst(llm, sql).analyze("how many rows?")
    assert [r.ok for r in a.attempts] == [False, True]
    assert a.final is not None and a.final.rows == [[10]]
    assert "missing" in llm.seen[1][-1]["content"]  # the error went back to the model
    assert "TABLE t" in llm.seen[0][0]["content"]  # the schema is in the prompt


def test_query_with_a_bad_join_is_sent_back_not_run(sql: SqlRunner) -> None:
    # The tables do not exist here: had the first query run, its error would be a
    # catalog error, not the join check's explanation.
    bad = ("SELECT count(*) FROM store_returns "
           "JOIN store_sales ON sr_ticket_number = ss_ticket_number")
    llm = ScriptedLLM([f"```sql\n{bad}\n```", "```sql\nSELECT count(*) FROM t\n```"])
    a = _analyst(llm, sql).analyze("how many store returns?")
    assert [r.ok for r in a.attempts] == [False, True]
    assert a.attempts[0].error is not None and a.attempts[0].error.startswith("Join check: ")
    feedback = llm.seen[1][-1]["content"]
    assert feedback.startswith("The query was not run: Join check: ")
    assert "sr_item_sk = ss_item_sk" in feedback


def test_empty_result_triggers_a_retry(sql: SqlRunner) -> None:
    llm = ScriptedLLM([
        "```sql\nSELECT n FROM t WHERE cat = 'home'\n```",  # wrong case: no rows
        "```sql\nSELECT n FROM t WHERE cat = 'Home' LIMIT 1\n```",
    ])
    a = _analyst(llm, sql).analyze("q")
    assert len(a.attempts) == 2 and a.final is not None
    assert "case-sensitive" in llm.seen[1][-1]["content"]


def test_reply_without_sql_asks_again(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["You could count rows.", "```sql\nSELECT 1\n```"])
    a = _analyst(llm, sql).analyze("q")
    assert len(a.llm_results) == 2 and len(a.attempts) == 1 and a.final is not None


def test_gives_up_after_max_retries(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["```sql\nSELECT nope FROM t\n```"] * 3)
    a = _analyst(llm, sql, retries=2).analyze("q")
    assert len(a.attempts) == 3 and a.final is None


def test_agent_answers_from_the_result_and_appends_the_sql_that_ran(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["```sql\nSELECT count(*) AS n FROM t\n```", "There are 10 rows."])
    agent = SqlAnalystAgent(llm, analyst=_analyst(llm, sql))  # type: ignore[arg-type]
    trace = agent.run("how many rows?")
    assert trace.stop_reason == "answer"
    assert trace.answer.startswith("There are 10 rows.")
    assert "SELECT count(*) AS n FROM t" in trace.answer
    assert trace.llm_calls == 2 and trace.last_ok_sql is not None
    assert "10" in llm.seen[1][-1]["content"]  # the answer step saw the result


def test_agent_reports_when_no_query_worked(sql: SqlRunner) -> None:
    llm = ScriptedLLM(["```sql\nSELECT nope FROM t\n```"] * 4)
    trace = SqlAnalystAgent(llm, analyst=_analyst(llm, sql)).run("q")  # type: ignore[arg-type]
    assert trace.stop_reason == "no_sql" and trace.last_ok_sql is None


# --- schema retrieval on the real warehouse ---------------------------------------------


@pytest.mark.requires_data
def test_schema_retrieval_on_the_warehouse() -> None:
    from analyst.config import settings

    if not settings.resolved_warehouse_path().exists():
        pytest.skip("warehouse not generated")
    from analyst.tools.schema_index import SchemaIndex

    idx = SchemaIndex(SqlRunner())
    assert len(idx.tables) == 24
    ctx = idx.retrieve("What was the total store return amount for bedding in 2001?")
    assert {"store_returns", "date_dim", "item"} <= set(ctx.tables)
    hint = "'bedding' is a value of item.i_class (in i_category 'Home')"
    assert any(hint in g for g in ctx.glossary)
    assert any("return_amt" in g for g in ctx.glossary)  # "return amount" defined
    assert "sr_return_amt" in ctx.text and "joins date_dim.d_date_sk" in ctx.text
    ctx = idx.retrieve("Which 5 customer states generated the most web sales revenue (net paid)?")
    assert "customer_address" in ctx.tables
    assert any("net_paid" in g for g in ctx.glossary)
