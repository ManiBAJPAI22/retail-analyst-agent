"""SQL analyst: schema retrieval, one query, read the error, retry.

Built against the baseline's measured failures (eval/results): the single agent
guessed column names and rarely got a working query. This agent:

1. retrieves the relevant tables, with every column described and join keys
   spelled out, plus matching glossary definitions and value hints;
2. asks for one SQL query in a ```sql block (no tool calling, so tool-call
   formatting problems such as finding F1 do not arise);
3. checks its joins before running it (tools/sql_check.py: a join that pairs
   every row with every row, or a returns-to-sales join on one key only, gives
   wrong numbers rather than errors, so such a query is sent back, not run);
   then runs it read-only; on a join problem, an error or an empty result,
   sends that back and asks for a corrected query, up to `max_retries` times;
4. writes the answer in a separate short call that sees only the question,
   the query and its result, and appends the query that ran.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from analyst.agents.baseline import Step, Trace
from analyst.llm.client import ChatResult, LLMClient, Message
from analyst.tools.schema_index import SchemaContext, SchemaIndex
from analyst.tools.sql import SqlResult, SqlRunner
from analyst.tools.sql_check import join_problems
from analyst.tracing import set_output, span

SQL_SYSTEM = """\
You write DuckDB SQL for a retail warehouse (TPC-DS). Use only the tables and
columns listed below; join through the keys shown. If the question also asks
what customers say, ignore that part: answer only the data part. Answer with
exactly one read-only query in a ```sql code block and nothing else.

{schema}
"""

ANSWER_SYSTEM = """\
You are a retail data analyst. Answer the question in one to three sentences
using only the query result provided. State the exact values from the result
(names, numbers) as they appear; do not round them unless asked. If the result
is empty or does not answer the question, say so. Do not include SQL.
"""

JOIN_CHECK = "Join check: "
_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)
_BARE_SQL = re.compile(r"^\s*(select|with)\b", re.I)


def extract_sql(text: str) -> str | None:
    """The query from a ```sql block, or the whole reply if it is bare SQL."""
    if m := _SQL_BLOCK.search(text):
        sql = m.group(1).strip()
        return sql or None
    return text.strip() if _BARE_SQL.match(text) else None


@dataclass
class SqlAnalysis:
    question: str
    schema: SchemaContext
    attempts: list[SqlResult] = field(default_factory=list)
    llm_results: list[ChatResult] = field(default_factory=list)

    @property
    def final(self) -> SqlResult | None:
        last = self.attempts[-1] if self.attempts else None
        return last if last and last.ok else None


class SqlAnalyst:
    def __init__(
        self,
        llm: LLMClient,
        sql: SqlRunner | None = None,
        schema: SchemaIndex | None = None,
        max_retries: int = 3,
    ) -> None:
        self.llm = llm
        self.sql = sql or SqlRunner()
        self.schema = schema or SchemaIndex(self.sql)
        self.max_retries = max_retries

    def analyze(self, question: str) -> SqlAnalysis:
        with span("schema_retrieval", "RETRIEVER", input_value=question) as s:
            ctx = self.schema.retrieve(question)
            set_output(s, {"tables": ctx.tables, "definitions": ctx.glossary})
        analysis = SqlAnalysis(question=question, schema=ctx)
        messages: list[Message] = [
            {"role": "system", "content": SQL_SYSTEM.format(schema=ctx.text)},
            {"role": "user", "content": question},
        ]
        for _ in range(1 + self.max_retries):
            reply = self.llm.chat(messages, max_tokens=1024)
            analysis.llm_results.append(reply)
            messages.append({"role": "assistant", "content": reply.content})
            sql = extract_sql(reply.content)
            if sql is None:
                messages.append({"role": "user", "content":
                                 "Reply with one SQL query in a ```sql block."})
                continue
            if problems := join_problems(sql, self.schema.prefixes):
                # Wrong joins return wrong numbers, not errors: do not run the query.
                with span("sql.join_check", "TOOL", input_value={"sql": sql}) as s:
                    result = SqlResult(sql=sql, error=JOIN_CHECK + " ".join(problems))
                    set_output(s, result.error, ok=False)
            else:
                with span("tool.run_sql", "TOOL", input_value={"sql": sql},
                          **{"tool.name": "run_sql"}) as s:
                    result = self.sql.run(sql)
                    set_output(s, result.to_text(), ok=result.ok)
            analysis.attempts.append(result)
            if result.ok and result.rows:
                break
            feedback = (
                f"The query was not run: {result.error}"
                if result.error and result.error.startswith(JOIN_CHECK) else
                f"The query failed: {result.error}" if not result.ok else
                "The query returned no rows. Check the filters: text values are "
                "case-sensitive and must match the values given above."
            )
            if any(a.sql.strip() == sql.strip() for a in analysis.attempts[:-1]):
                feedback += " You returned the same query as before; write a different one."
            messages.append({"role": "user", "content":
                             f"{feedback}\nReturn a corrected query in a ```sql block."})
        return analysis


class SqlAnalystAgent:
    """Warehouse questions end to end: analysis, then a short written answer."""

    name = "sql_analyst (schema retrieval + retries, warehouse only)"

    def __init__(self, llm: LLMClient, analyst: SqlAnalyst | None = None) -> None:
        self.llm = llm
        self.analyst = analyst or SqlAnalyst(llm)

    def run(self, question: str) -> Trace:
        with span("sql_analyst_agent", "AGENT", input_value=question) as s:
            trace = self._run(question)
            s.set_attribute("agent.stop_reason", trace.stop_reason)
            s.set_attribute("agent.sql_attempts", len(trace.sql_runs))
            set_output(s, trace.answer, ok=trace.stop_reason == "answer")
        return trace

    def _run(self, question: str) -> Trace:
        trace = Trace(question=question)
        started = time.monotonic()
        analysis = self.analyst.analyze(question)
        for r in analysis.llm_results:
            _account(trace, r)
        for res in analysis.attempts:
            trace.sql_runs.append(res)
            output = res.to_text()[:2000]
            trace.steps.append(Step("run_sql", {"sql": res.sql}, output, res.ok, False))
            trace.tool_seconds += res.seconds
        final = analysis.final
        if final is None:
            trace.stop_reason = "no_sql"
            trace.answer = "I could not produce a working query for this question."
        else:
            reply = self.llm.chat(
                [
                    {"role": "system", "content": ANSWER_SYSTEM},
                    {"role": "user", "content":
                     f"Question: {question}\n\nQuery result:\n{final.to_text()}"},
                ],
                max_tokens=512,
            )
            _account(trace, reply)
            trace.answer = f"{reply.content.strip()}\n\n```sql\n{final.sql}\n```"
            trace.stop_reason = "answer"
        trace.wall_seconds = time.monotonic() - started
        return trace


def _account(trace: Trace, result: ChatResult) -> None:
    trace.llm_calls += 1
    trace.cached_calls += result.cached
    trace.input_tokens += result.usage.input_tokens
    trace.output_tokens += result.usage.output_tokens
    trace.llm_seconds += result.latency_s
