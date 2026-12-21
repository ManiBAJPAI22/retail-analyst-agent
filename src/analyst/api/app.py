"""HTTP API for the demo: the full four-agent system with conversation memory.

Run:  uv run uvicorn analyst.api.app:app --host 127.0.0.1 --port 8000

Each session keeps its own conversation (follow-ups resolve against it). The
agents share one model client, one read-only DuckDB connection and one embedded
Qdrant store, and none of these is safe to use from two threads at once, so
questions are answered one at a time behind a lock. A local 7B model answers
one question at a time anyway.
"""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analyst.agents.baseline import Trace
from analyst.agents.memory import Agent, ConversationAgent
from analyst.llm.client import LLMClient, QuotaExhausted

MAX_SESSIONS = 100  # oldest conversation is dropped past this
MAX_RESULT_ROWS = 50  # rows returned to the client; the model saw up to the tool's cap
_SQL_BLOCK = re.compile(r"\s*```sql\n.*?```\s*$", re.S)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)


class Table(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    total_rows: int
    truncated: bool  # the query result itself hit the tool's row cap


class Review(BaseModel):
    review_id: str
    rating: float | None = None
    title: str | None = None
    text: str | None = None
    product_title: str | None = None
    tpcds_class: str | None = None


class ReviewerVerdict(BaseModel):
    ran: bool
    initial_ok: bool | None = None
    final_ok: bool | None = None
    rounds: int = 0
    issues: list[str] = []  # from the last round


class AskResponse(BaseModel):
    session_id: str
    question: str
    standalone_question: str
    rewritten: bool
    answer: str  # prose only; the SQL is returned separately
    sql: str | None
    sql_attempts: int
    result: Table | None
    cited_reviews: list[Review]
    unknown_citations: list[str]  # cited IDs that were not retrieved for this answer
    reviewer: ReviewerVerdict
    llm_calls: int
    cached_calls: int
    latency_seconds: float  # model time plus tool time
    wall_seconds: float


def to_response(session_id: str, trace: Trace) -> AskResponse:
    last = trace.last_ok_sql
    result = None
    if last is not None:
        result = Table(columns=last.columns, rows=last.rows[:MAX_RESULT_ROWS],
                       total_rows=len(last.rows), truncated=last.truncated)
    cited, unknown = [], []
    for rid in trace.cited_ids:
        payload = trace.evidence.get(rid)
        if payload is None:
            unknown.append(rid)
        else:
            cited.append(Review.model_validate(payload | {"review_id": rid}))
    reviews = [s for s in trace.steps if s.tool == "review"]
    verdict = ReviewerVerdict(ran=bool(reviews))
    if reviews:
        verdict.initial_ok = trace.notes.get("review_initial_ok")
        verdict.final_ok = trace.notes.get("review_final_ok")
        verdict.rounds = len(reviews)
        verdict.issues = [] if reviews[-1].ok else reviews[-1].output.split("; ")
    return AskResponse(
        session_id=session_id,
        question=trace.question,
        standalone_question=trace.notes.get("standalone_question", trace.question),
        rewritten=bool(trace.notes.get("rewritten")),
        answer=_SQL_BLOCK.sub("", trace.answer).strip(),
        sql=last.sql if last else None,
        sql_attempts=len(trace.sql_runs),
        result=result,
        cited_reviews=cited,
        unknown_citations=unknown,
        reviewer=verdict,
        llm_calls=trace.llm_calls,
        cached_calls=trace.cached_calls,
        latency_seconds=round(trace.latency_seconds, 2),
        wall_seconds=round(trace.wall_seconds, 2),
    )


def default_build() -> tuple[Agent, LLMClient]:
    from analyst.agents.graph import MultiAgent  # heavy: loads schema index and models
    from analyst.tracing import setup_tracing

    setup_tracing("retail-analyst-api")
    llm = LLMClient.from_settings()
    return MultiAgent(llm, reviewer=True), llm


def create_app(build: Callable[[], tuple[Agent, LLMClient]] = default_build) -> FastAPI:
    state: dict[str, Any] = {}
    sessions: OrderedDict[str, ConversationAgent] = OrderedDict()
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["agent"], state["llm"] = build()
        yield

    app = FastAPI(title="Retail analyst agent", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        llm: LLMClient = state["llm"]
        return {"status": "ok", "model": llm.model, "sessions": len(sessions)}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "question is empty")
        with lock:
            sid = req.session_id or uuid.uuid4().hex
            convo = sessions.get(sid)
            if convo is None:
                convo = ConversationAgent(state["agent"], state["llm"])
                sessions[sid] = convo
                while len(sessions) > MAX_SESSIONS:
                    sessions.popitem(last=False)
            sessions.move_to_end(sid)
            try:
                trace = convo.ask(question)
            except QuotaExhausted as e:
                raise HTTPException(503, f"model quota exhausted: {e}") from e
        return to_response(sid, trace)

    @app.delete("/sessions/{session_id}")
    def reset(session_id: str) -> dict[str, bool]:
        with lock:
            existed = sessions.pop(session_id, None) is not None
        return {"reset": existed}

    return app


app = create_app()
