"""Baseline: one LLM with tools, no planner, memory or reviewer.

This is the reference the four-agent system is measured against. The model gets
three tools (inspect a table, run read-only SQL, search reviews) and loops:
call tools, read results, answer. Everything it does is recorded in a trace so
the evaluation can grade the SQL it ran and the reviews it found and cited.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from analyst.llm.client import ChatResult, LLMClient, Message, QuotaExhausted, Tool, ToolCall
from analyst.tools.search import ReviewSearchTool
from analyst.tools.sql import SqlResult, SqlRunner
from analyst.tracing import set_output, span

MAX_STEPS = 8
CITATION = re.compile(r"\b(?:ELEC|HOME)-[0-9a-f]{12}\b")

TOOLS: list[Tool] = [
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "List the columns and types of one warehouse table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string", "description": "Table name"}},
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Run one read-only DuckDB SQL query (SELECT or WITH) on the warehouse. "
                "Returns up to 200 rows, or the error message."
            ),
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reviews",
            "description": (
                "Search customer reviews (Electronics and Home products). Returns reviews "
                "with IDs like [ELEC-0123456789ab] to cite."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for"},
                    "k": {"type": "integer", "description": "Number of reviews, 1-20"},
                    "tpcds_category": {"type": "string", "enum": ["Electronics", "Home"]},
                    "tpcds_class": {
                        "type": "string",
                        "description": "Warehouse item class, e.g. audio, televisions, bedding",
                    },
                    "min_rating": {"type": "number"},
                    "max_rating": {"type": "number"},
                },
                "required": ["query"],
            },
        },
    },
]

SYSTEM_PROMPT = """\
You are a retail data analyst. Answer the user's question using the tools.

Data:
- A TPC-DS retail warehouse in DuckDB. Tables: {tables}.
  Sales facts: store_sales, web_sales, catalog_sales. Returns: store_returns,
  web_returns, catalog_returns. Join dates through date_dim (d_date_sk, d_year,
  d_qoy, d_moy) and products through item (i_item_sk, i_category, i_class).
  Use describe_table to see a table's columns before querying it.
- Customer reviews, searchable with search_reviews. Each review has an ID, a
  rating, and the warehouse category and class its product maps to.

Rules:
- Get every number from a query result; never estimate or invent figures.
- Quote reviews only from search results, and cite them by ID in brackets.
- If a query fails, read the error, fix the SQL and try again.
- In the final answer, state the result, then show the SQL you relied on.
"""


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    output: str
    ok: bool
    recovered: bool  # the model wrote this call as text (docs/findings.md, F1)


@dataclass
class Trace:
    question: str
    answer: str = ""
    stop_reason: str = ""  # answer | max_steps | error
    steps: list[Step] = field(default_factory=list)
    sql_runs: list[SqlResult] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)  # in first-seen order
    llm_calls: int = 0
    cached_calls: int = 0
    recovered_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_seconds: float = 0.0  # sum of original call latencies, cache or not
    tool_seconds: float = 0.0  # time spent running SQL and search
    wall_seconds: float = 0.0  # includes rate-limit waits; near zero on cache replays
    notes: dict[str, Any] = field(default_factory=dict)  # agent-specific facts (reviewer)
    # Retrieved review payloads by ID, for display (the demo). Not written to run files.
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def latency_seconds(self) -> float:
        """Model time plus tool time: stable across cache replays, excludes rate-limit waits."""
        return self.llm_seconds + self.tool_seconds

    @property
    def cited_ids(self) -> list[str]:
        return list(dict.fromkeys(CITATION.findall(self.answer)))

    @property
    def last_ok_sql(self) -> SqlResult | None:
        return next((r for r in reversed(self.sql_runs) if r.ok), None)

    def to_dict(self) -> dict[str, Any]:
        last = self.last_ok_sql
        return {
            "question": self.question,
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "steps": [s.__dict__ for s in self.steps],
            "sql": [r.sql for r in self.sql_runs],
            "last_ok_sql": last.sql if last else None,
            "retrieved_ids": self.retrieved_ids,
            "cited_ids": self.cited_ids,
            "llm_calls": self.llm_calls,
            "cached_calls": self.cached_calls,
            "recovered_calls": self.recovered_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_seconds": round(self.llm_seconds, 3),
            "tool_seconds": round(self.tool_seconds, 3),
            "latency_seconds": round(self.latency_seconds, 3),
            "wall_seconds": round(self.wall_seconds, 3),
            "notes": self.notes,
        }


class BaselineAgent:
    def __init__(
        self,
        llm: LLMClient,
        sql: SqlRunner | None = None,
        search: ReviewSearchTool | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.llm = llm
        self.sql = sql or SqlRunner()
        self.search = search or ReviewSearchTool()
        self.max_steps = max_steps

    def _system_prompt(self) -> str:
        res = self.sql.run(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' ORDER BY 1"
        )
        hidden = {"reviews", "products", "product_map", "category_defaults"}
        tables = [
            r[0] for r in res.rows if r[0] not in hidden and not str(r[0]).endswith("_manifest")
        ]
        return SYSTEM_PROMPT.format(tables=", ".join(tables))

    def run(self, question: str) -> Trace:
        with span("baseline_agent", "AGENT", input_value=question) as s:
            trace = self._run(question)
            s.set_attribute("agent.stop_reason", trace.stop_reason)
            s.set_attribute("agent.llm_calls", trace.llm_calls)
            s.set_attribute("agent.recovered_calls", trace.recovered_calls)
            set_output(s, trace.answer, ok=trace.stop_reason == "answer")
        return trace

    def _run(self, question: str) -> Trace:
        trace = Trace(question=question)
        started = time.monotonic()
        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": question},
        ]
        try:
            for _ in range(self.max_steps):
                result = self.llm.chat(messages, tools=TOOLS)
                self._account(trace, result)
                messages.append(result.assistant_message())
                if not result.tool_calls:
                    trace.answer = result.content.strip()
                    trace.stop_reason = "answer"
                    break
                for call in result.tool_calls:
                    output = self._execute(call, trace)
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": output}
                    )
            else:
                trace.stop_reason = "max_steps"
        except QuotaExhausted:
            raise  # a provider limit, not a model failure: let the eval runner stop cleanly
        except Exception as e:  # recorded, so one bad question doesn't stop an eval run
            trace.stop_reason = "error"
            trace.answer = f"{type(e).__name__}: {e}"
        trace.wall_seconds = time.monotonic() - started
        return trace

    @staticmethod
    def _account(trace: Trace, result: ChatResult) -> None:
        trace.llm_calls += 1
        trace.cached_calls += result.cached
        trace.recovered_calls += sum(tc.recovered for tc in result.tool_calls)
        trace.input_tokens += result.usage.input_tokens
        trace.output_tokens += result.usage.output_tokens
        trace.llm_seconds += result.latency_s

    def _execute(self, call: ToolCall, trace: Trace) -> str:
        started = time.monotonic()
        with span(
            f"tool.{call.name}", "TOOL", input_value=call.arguments,
            **{"tool.name": call.name, "tool.recovered_from_text": call.recovered},
        ) as s:
            try:
                output = self._dispatch(call, trace)
            finally:
                trace.tool_seconds += time.monotonic() - started
            set_output(s, output, ok=trace.steps[-1].ok if trace.steps else True)
        return output

    def _dispatch(self, call: ToolCall, trace: Trace) -> str:
        args = call.arguments
        if "_unparsed" in args:
            output, ok = f"ERROR: could not parse tool arguments: {args['_unparsed']}", False
        elif call.name == "run_sql":
            res = self.sql.run(str(args.get("sql", "")))
            trace.sql_runs.append(res)
            output, ok = res.to_text(), res.ok
        elif call.name == "describe_table":
            output, ok = self._describe(str(args.get("table", "")))
        elif call.name == "search_reviews":
            output, hits = self.search.run(args)
            ok = not output.startswith("ERROR")
            for h in hits:
                if h.review_id not in trace.retrieved_ids:
                    trace.retrieved_ids.append(h.review_id)
        else:
            output, ok = f"ERROR: unknown tool {call.name!r}", False
        trace.steps.append(Step(call.name, args, output[:2000], ok, call.recovered))
        return output

    def _describe(self, table: str) -> tuple[str, bool]:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
            return f"ERROR: invalid table name {table!r}", False
        res = self.sql.run(
            "SELECT column_name, data_type FROM information_schema.columns "
            f"WHERE table_schema = 'main' AND table_name = '{table}' ORDER BY ordinal_position"
        )
        if res.ok and not res.rows:
            return f"ERROR: no table named {table!r}", False
        return res.to_text(), res.ok


def answer(question: str) -> dict[str, Any]:
    """Convenience: run the baseline once with settings from .env."""
    agent = BaselineAgent(LLMClient.from_settings())
    return agent.run(question).to_dict()


if __name__ == "__main__":
    import sys

    print(json.dumps(answer(" ".join(sys.argv[1:])), indent=2, default=str))
