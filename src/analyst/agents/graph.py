"""The multi-agent graph: planner -> SQL analyst -> review researcher -> answer.

Each step runs only if the plan needs it. The SQL step runs before the review
step so that a combined question can search reviews for the class the data
part found (plan.review_class_from_sql). The answer writer sees only the query
result and the retrieved reviews, must cite review IDs, and must say when there
is no review evidence. The query that ran is appended to the answer by code.

No step uses tool calling, so tool-call formatting problems (finding F1) do not
arise. The reviewer agent (checking the answer against the evidence) is the
next addition.
"""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from analyst.agents.baseline import Step, Trace
from analyst.agents.planner import Plan, Planner, data_part
from analyst.agents.researcher import Research, Researcher
from analyst.agents.reviewer import (
    repair_copied_labels,
    result_summary,
    review_answer,
    review_sentences,
    strip_invalid_citations,
    without_order_and_limit,
)
from analyst.agents.sql_analyst import SqlAnalysis, SqlAnalyst
from analyst.llm.client import ChatResult, LLMClient
from analyst.tools.schema_index import SchemaIndex
from analyst.tools.sql import SqlRunner
from analyst.tracing import set_output, span

ANSWER_SYSTEM = """\
You are a retail data analyst answering a business question.
Use only the evidence given: the query result for figures, the customer
reviews for what customers say.
- State figures exactly as they appear in the query result.
- When you describe what customers say, cite review IDs in square brackets,
  copied exactly from the evidence list. Cite only IDs that appear there.
- If the question asks about reviews but no reviews are given, say there is no
  review evidence for it. Never describe reviews you were not given.
- If the query result is missing or empty, say the figures are not available.
- Read the query to see what the result rows are: its filters tell you, for
  example, which category or year every row belongs to. The result answers the
  question; never say the data shows nothing when it has rows.
Answer in three to six sentences. Do not include SQL.
"""


class State(TypedDict, total=False):
    question: str
    plan: Plan
    analysis: SqlAnalysis
    research: Research
    review_class: str | None
    answer: str
    draft: str  # the answer prose, without the appended SQL
    reviews_unavailable: bool  # the plan wanted reviews, but review search is switched off
    answer_from_result: bool  # the prose was replaced by a sentence built from the result
    label_repairs: list[str]  # opaque result values the model retyped wrongly, fixed
    review_round: int
    feedback: list[str]
    reviews: list[dict[str, Any]]
    llm: list[ChatResult]


FROM_RESULT_NOTE = (
    "Note: the written answer did not match the query result, so this answer was built "
    "from the result itself."
)

UNVERIFIED_NOTE = (
    "Note: the reviewer could not verify every statement above against the query "
    "result and the reviews."
)


class MultiAgent:
    name = "multi_agent (planner + SQL analyst + review researcher)"

    def __init__(
        self,
        llm: LLMClient,
        sql: SqlRunner | None = None,
        schema: SchemaIndex | None = None,
        researcher: Researcher | None = None,
        reviewer: bool = False,
        sql_llm: LLMClient | None = None,
        reviews_enabled: bool = True,
    ) -> None:
        self.llm = llm
        self.reviewer = reviewer
        self.reviews_enabled = reviews_enabled
        self.sql = sql or SqlRunner()
        self.schema = schema or SchemaIndex(self.sql)
        # The SQL analyst may use its own model (for example the fine-tuned one on vLLM).
        self.analyst = SqlAnalyst(sql_llm or llm, sql=self.sql, schema=self.schema)
        self.planner = Planner(llm, self.schema.item_values)
        self.researcher = researcher or Researcher()
        self.graph = self._build()

    # --- nodes ------------------------------------------------------------------------

    def _plan(self, state: State) -> State:
        q = state["question"]
        linked = sorted({h.split("'")[1] for h in self.schema.link_values(q) if "i_class" in h})
        with span("planner", "CHAIN", input_value=q) as s:
            plan, reply = self.planner.plan(q, linked)
            set_output(s, plan.to_dict())
        update: State = {"plan": plan, "llm": [*state.get("llm", []), reply]}
        if plan.needs_reviews and not self.reviews_enabled:
            plan.needs_reviews = False  # hosted demo: answer the data part, say why not more
            plan.review_class_from_sql = False
            update["reviews_unavailable"] = True
        return update

    def _sql(self, state: State) -> State:
        plan = state["plan"]
        q = state["question"]
        # The analyst gets only the figures part of a combined question.
        combined = plan.needs_reviews or state.get("reviews_unavailable", False)
        analysis = self.analyst.analyze(data_part(q) if combined else q)
        update: State = {"analysis": analysis, "llm": [*state["llm"], *analysis.llm_results]}
        if plan.review_class_from_sql and analysis.final and analysis.final.rows:
            first = str(analysis.final.rows[0][0])
            if first in self.planner.classes:
                update["review_class"] = first
        return update

    def _research(self, state: State) -> State:
        plan = state["plan"]
        cls = state.get("review_class")
        if plan.review_class_from_sql and cls is None and "analysis" in state:
            # The data part did not name a known class: search nothing rather than guess.
            return {"research": Research(query=plan.review_query or "", filters=None)}
        cat = self.planner.classes.get(cls) if cls else None
        return {"research": self.researcher.research(plan, tpcds_class=cls, tpcds_category=cat)}

    def _answer(self, state: State) -> State:
        parts = [f"Question: {state['question']}"]
        analysis = state.get("analysis")
        if analysis is not None:
            final = analysis.final
            if final is not None:
                # The query says what the rows are (here, which category they belong to);
                # without it a 7B misread "Electronics class" as a class (finding F11).
                parts.append("Query that produced the result (its sorting and row limit "
                             "left out):\n" + without_order_and_limit(final.sql))
            result = final.to_text(max_chars=2500) if final else "(no result)"
            parts.append("Query result:\n" + result)
        research = state.get("research")
        if research is not None:
            scope = research.filters.tpcds_class if research.filters else state.get("review_class")
            header = f"Customer reviews{f' (class: {scope})' if scope else ''}:"
            parts.append(f"{header}\n{research.passages() if research.hits else '(none found)'}")
        if state.get("reviews_unavailable"):
            parts.append("Customer reviews are not available in this hosted demo. If the "
                         "question asks what customers say, answer the data part and say "
                         "in one sentence that review search is not available here.")
        if feedback := state.get("feedback"):
            # Revision round: same evidence, plus the previous answer and its problems.
            parts.append(
                f"Your previous answer:\n{state['draft']}\n\n"
                "A reviewer checked it against the evidence and found these problems:\n"
                + "\n".join(f"- {f}" for f in feedback)
                + "\n\nWrite a corrected answer that fixes them, using only the evidence "
                "above. Name result values exactly as they appear in the query result."
            )
        reply = self.llm.chat(
            [{"role": "system", "content": ANSWER_SYSTEM},
             {"role": "user", "content": "\n\n".join(parts)}],
            max_tokens=600,
        )
        draft = reply.content.strip()
        rows = analysis.final.rows if analysis is not None and analysis.final else None
        draft, repairs = repair_copied_labels(draft, rows)
        return {"draft": draft, "answer": self._with_sql(draft, state),
                "llm": [*state["llm"], reply],
                "label_repairs": [*state.get("label_repairs", []), *repairs]}

    @staticmethod
    def _with_sql(draft: str, state: State) -> str:
        analysis = state.get("analysis")
        if analysis is not None and analysis.final is not None:
            return f"{draft}\n\n```sql\n{analysis.final.sql}\n```"
        return draft

    def _review(self, state: State) -> State:
        analysis = state.get("analysis")
        rows = analysis.final.rows if analysis is not None and analysis.final else None
        research = state.get("research")
        retrieved = {h.review_id: str(h.payload.get("text", "")) for h in research.hits} \
            if research is not None else {}
        round_ = state.get("review_round", 0)
        with span("reviewer", "CHAIN", input_value=state["draft"]) as s:
            columns = analysis.final.columns if analysis is not None and analysis.final else None
            r = review_answer(state["draft"], state["question"], rows, retrieved, columns)
            set_output(s, {"round": round_, "issues": r.issues}, ok=r.ok)
        reviews = [*state.get("reviews", []), {"round": round_, "issues": r.issues}]
        if r.ok:
            return {"reviews": reviews}
        final = analysis.final if analysis is not None else None
        summary = result_summary(final.columns, final.rows) if final is not None else None
        misread = bool(r.denials or r.missing_labels)  # the prose does not match the result
        if round_ == 0:
            feedback = list(r.issues)
            if misread and summary:
                feedback.append(f"The query result answers the question: {summary}. State "
                                "that as the answer; do not say there was no data.")
            return {"reviews": reviews, "review_round": 1, "feedback": feedback}
        if misread and summary:
            # Still contradicting the result after one revision: answer from the result
            # itself, which cannot misstate it, keeping any sentences about reviews.
            kept = " ".join(review_sentences(
                strip_invalid_citations(state["draft"], r.invalid_citations)))
            draft = f"From the query result: {summary}." + (f" {kept}" if kept else "")
            draft = f"{draft}\n\n{FROM_RESULT_NOTE}"
            return {"reviews": reviews, "draft": draft, "answer": self._with_sql(draft, state),
                    "answer_from_result": True}
        # Still failing after one revision: drop citations that point nowhere and say so.
        draft = strip_invalid_citations(state["draft"], r.invalid_citations)
        draft = f"{draft}\n\n{UNVERIFIED_NOTE}"
        return {"reviews": reviews, "draft": draft, "answer": self._with_sql(draft, state)}

    @staticmethod
    def _after_review(state: State) -> str:
        """Rewrite once if the first review found problems; otherwise finish."""
        reviews = state.get("reviews", [])
        return "answer" if len(reviews) == 1 and reviews[0]["issues"] else END

    # --- wiring -----------------------------------------------------------------------

    def _build(self) -> Any:
        g = StateGraph(State)
        g.add_node("plan", self._plan)
        g.add_node("sql", self._sql)
        g.add_node("research", self._research)
        g.add_node("answer", self._answer)
        g.add_edge(START, "plan")
        g.add_conditional_edges(
            "plan",
            lambda s: "sql" if s["plan"].needs_sql else
            ("research" if s["plan"].needs_reviews else "answer"),
            ["sql", "research", "answer"],
        )
        g.add_conditional_edges(
            "sql", lambda s: "research" if s["plan"].needs_reviews else "answer",
            ["research", "answer"],
        )
        g.add_edge("research", "answer")
        if not self.reviewer:
            g.add_edge("answer", END)
            return g.compile()
        g.add_node("review", self._review)
        g.add_edge("answer", "review")
        g.add_conditional_edges("review", self._after_review, ["answer", END])
        return g.compile()

    # --- entry point ------------------------------------------------------------------

    def run(self, question: str) -> Trace:
        with span("multi_agent", "AGENT", input_value=question) as s:
            started = time.monotonic()
            state: State = self.graph.invoke({"question": question, "llm": []})
            trace = self._to_trace(question, state)
            trace.wall_seconds = time.monotonic() - started
            s.set_attribute("agent.plan", str(state["plan"].to_dict()))
            set_output(s, trace.answer)
        return trace

    @staticmethod
    def _to_trace(question: str, state: State) -> Trace:
        trace = Trace(question=question, answer=state.get("answer", ""), stop_reason="answer")
        plan = state["plan"]
        trace.steps.append(Step("plan", {}, str(plan.to_dict()), not plan.fallback, False))
        if analysis := state.get("analysis"):
            for res in analysis.attempts:
                trace.sql_runs.append(res)
                output = res.to_text()[:2000]
                trace.steps.append(Step("run_sql", {"sql": res.sql}, output, res.ok, False))
                trace.tool_seconds += res.seconds
        if (research := state.get("research")) is not None:
            ids = [h.review_id for h in research.hits]
            trace.retrieved_ids = ids
            trace.evidence = {h.review_id: dict(h.payload) for h in research.hits}
            trace.tool_seconds += research.seconds
            searched = research.filters is not None
            output = " ".join(ids) if searched else "skipped: no known class to search for"
            args = {"query": research.query}
            trace.steps.append(Step("search_reviews", args, output, True, False))
        if reviews := state.get("reviews"):
            for rv in reviews:
                trace.steps.append(Step("review", {"round": rv["round"]},
                                        "; ".join(rv["issues"]) or "ok", not rv["issues"], False))
            trace.notes["review_initial_ok"] = not reviews[0]["issues"]
            trace.notes["review_final_ok"] = not reviews[-1]["issues"]
            trace.notes["review_rounds"] = len(reviews)
        if repairs := state.get("label_repairs"):
            trace.notes["label_repairs"] = repairs
        if state.get("answer_from_result"):
            trace.notes["answer_from_result"] = True
        for r in state.get("llm", []):
            trace.llm_calls += 1
            trace.cached_calls += r.cached
            trace.input_tokens += r.usage.input_tokens
            trace.output_tokens += r.usage.output_tokens
            trace.llm_seconds += r.latency_s
        return trace
