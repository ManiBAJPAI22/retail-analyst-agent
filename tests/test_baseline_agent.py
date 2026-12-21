"""Baseline agent loop with a scripted LLM (no model needed), plus a live smoke test."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest

from analyst.agents.baseline import BaselineAgent
from analyst.llm.client import ChatResult, LLMClient, ToolCall, Usage
from analyst.retrieval.search import Hit
from analyst.tools.sql import SqlRunner


class ScriptedLLM:
    """Returns pre-written turns in order and records the messages it was sent."""

    def __init__(self, turns: list[ChatResult]) -> None:
        self.turns = turns
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any = None, **_: Any) -> ChatResult:
        self.seen.append(list(messages))
        return self.turns[len(self.seen) - 1]


def _turn(content: str = "", calls: list[ToolCall] | None = None) -> ChatResult:
    return ChatResult(content, calls or [], "stop", Usage(50, 10), "scripted", 0.5)


class FakeSearch:
    def run(self, args: dict[str, Any]) -> tuple[str, list[Hit]]:
        hits = [Hit("ELEC-aaaaaaaaaaaa", 1.0, {}), Hit("ELEC-bbbbbbbbbbbb", 0.9, {})]
        return "[ELEC-aaaaaaaaaaaa] ...\n[ELEC-bbbbbbbbbbbb] ...", hits


@pytest.fixture
def sql(tmp_path: Path) -> SqlRunner:
    db = tmp_path / "w.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE store_returns AS SELECT range AS sr_item_sk FROM range(42)")
    con.close()
    return SqlRunner(db)


def test_runs_tools_then_answers_and_records_trace(sql: SqlRunner) -> None:
    llm = ScriptedLLM(
        [
            _turn(calls=[ToolCall("1", "run_sql", {"sql": "SELECT count(*) FROM nope"})]),
            _turn(calls=[ToolCall("2", "run_sql", {"sql": "SELECT count(*) FROM store_returns"})]),
            _turn(calls=[ToolCall("3", "search_reviews", {"query": "broken"}, recovered=True)]),
            _turn("There were 42 returns. One customer wrote it broke [ELEC-aaaaaaaaaaaa]."),
        ]
    )
    agent = BaselineAgent(llm, sql=sql, search=FakeSearch())  # type: ignore[arg-type]
    trace = agent.run("How many returns, and why?")

    assert trace.stop_reason == "answer"
    assert [s.tool for s in trace.steps] == ["run_sql", "run_sql", "search_reviews"]
    assert not trace.steps[0].ok and trace.steps[1].ok  # failed, then retried
    assert trace.last_ok_sql is not None and trace.last_ok_sql.rows == [[42]]
    assert trace.retrieved_ids == ["ELEC-aaaaaaaaaaaa", "ELEC-bbbbbbbbbbbb"]
    assert trace.cited_ids == ["ELEC-aaaaaaaaaaaa"]
    assert trace.llm_calls == 4 and trace.recovered_calls == 1
    assert trace.input_tokens == 200
    # The model saw the SQL error, so it could correct itself.
    tool_msgs = [m for m in llm.seen[1] if m["role"] == "tool"]
    assert tool_msgs[-1]["content"].startswith("ERROR:")
    # The system prompt lists the warehouse tables.
    assert "store_returns" in llm.seen[0][0]["content"]


def test_stops_after_max_steps(sql: SqlRunner) -> None:
    loop = [_turn(calls=[ToolCall(str(i), "run_sql", {"sql": "SELECT 1"})]) for i in range(3)]
    agent = BaselineAgent(ScriptedLLM(loop), sql=sql, search=FakeSearch(), max_steps=3)  # type: ignore[arg-type]
    trace = agent.run("q")
    assert trace.stop_reason == "max_steps" and trace.llm_calls == 3


def test_unknown_tool_and_bad_table_name_are_reported_not_raised(sql: SqlRunner) -> None:
    llm = ScriptedLLM(
        [
            _turn(calls=[ToolCall("1", "format_disk", {})]),
            _turn(calls=[ToolCall("2", "describe_table", {"table": "x; DROP"})]),
            _turn(calls=[ToolCall("3", "describe_table", {"table": "store_returns"})]),
            _turn("done"),
        ]
    )
    trace = BaselineAgent(llm, sql=sql, search=FakeSearch()).run("q")  # type: ignore[arg-type]
    assert [s.ok for s in trace.steps] == [False, False, True]
    assert "sr_item_sk" in trace.steps[2].output


def _ollama_up() -> bool:
    try:
        return httpx.get("http://127.0.0.1:11434/api/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.mark.requires_llm
@pytest.mark.requires_data
def test_live_local_model_answers_a_warehouse_question(tmp_path: Path) -> None:
    from analyst.config import settings

    if not _ollama_up() or not settings.resolved_warehouse_path().exists():
        pytest.skip("needs `ollama serve` with qwen2.5-coder:7b and the generated warehouse")
    llm = LLMClient(settings.ollama_base_url, "ollama", settings.ollama_model)
    trace = BaselineAgent(llm).run("How many rows does the store_returns table have?")
    assert trace.stop_reason == "answer", trace.to_dict()
    assert any(r.ok for r in trace.sql_runs)


def test_quota_exhaustion_propagates_instead_of_scoring_a_failure(sql: SqlRunner) -> None:
    from analyst.llm.client import QuotaExhausted

    class Exhausted:
        def chat(self, *a: Any, **k: Any) -> ChatResult:
            raise QuotaExhausted("daily cap")

    with pytest.raises(QuotaExhausted):
        BaselineAgent(Exhausted(), sql=sql, search=FakeSearch()).run("q")  # type: ignore[arg-type]


def test_latency_is_model_plus_tool_time(sql: SqlRunner) -> None:
    llm = ScriptedLLM([_turn(calls=[ToolCall("1", "run_sql", {"sql": "SELECT 1"})]), _turn("1")])
    trace = BaselineAgent(llm, sql=sql, search=FakeSearch()).run("q")  # type: ignore[arg-type]
    assert trace.llm_seconds == 1.0  # two scripted turns at 0.5 s each
    assert trace.tool_seconds > 0
    assert trace.latency_seconds == trace.llm_seconds + trace.tool_seconds
