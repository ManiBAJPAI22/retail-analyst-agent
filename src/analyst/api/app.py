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
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analyst.agents.baseline import Trace
from analyst.agents.cache import AnswerCache
from analyst.agents.memory import Agent, ConversationAgent
from analyst.config import settings
from analyst.governance.policy import ROLES
from analyst.llm.client import LLMClient, QuotaExhausted

MAX_SESSIONS = 100  # oldest conversation is dropped past this
MAX_RESULT_ROWS = 50  # rows returned to the client; the model saw up to the tool's cap
_SQL_BLOCK = re.compile(r"\s*```sql\n.*?```\s*$", re.S)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)
    # Self-declared in this demo (no login): governance shows the enforcement; a real
    # deployment would take the role from an authentication token.
    user: str = Field(default="anonymous", min_length=1, max_length=64)
    role: str = Field(default="analyst", max_length=32)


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
    role: str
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
    from_cache: bool  # answered from the answer cache (src/analyst/agents/cache.py)
    answer_from_result: bool  # the model's prose contradicted the result and was replaced


def to_response(session_id: str, trace: Trace, role: str = "analyst") -> AskResponse:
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
        role=role,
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
        from_cache=trace.notes.get("answer_cache") == "hit",
        answer_from_result=bool(trace.notes.get("answer_from_result")),
    )


AgentFor = Callable[[str, str], Agent]  # (role, user) -> the agent to answer with


class DailyCounter:
    """Questions asked per UTC day, for the hosted demo's cap. Kept in memory."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def get(self, day: str) -> int:
        return self._counts.get(day, 0)

    def increment(self, day: str) -> None:
        if day not in self._counts:  # a new day: forget the old ones
            self._counts.clear()
        self._counts[day] = self._counts.get(day, 0) + 1


class ModalDictCounter(DailyCounter):
    """The same count kept in a Modal Dict, so it survives the app sleeping and restarting
    (an in-memory count would reset and let the cap be bypassed by waiting)."""

    def __init__(self, name: str) -> None:
        import modal  # only on Modal (deploy/modal_demo.py)

        self._dict = modal.Dict.from_name(name, create_if_missing=True)

    def get(self, day: str) -> int:
        return int(self._dict.get(day, 0))

    def increment(self, day: str) -> None:
        self._dict[day] = self.get(day) + 1  # one container at most, so no race


def make_counter() -> DailyCounter:
    return ModalDictCounter(settings.demo_counter_dict) if settings.demo_counter_dict \
        else DailyCounter()


def default_build() -> tuple[AgentFor, LLMClient]:
    """One agent per role, each on its own governed SQL connection.

    The schema index and the review search are shared: they read no
    governed data (table layouts and reviews).
    """
    from analyst.agents.graph import MultiAgent  # heavy: loads schema index and models
    from analyst.agents.researcher import Researcher
    from analyst.governance.runner import GovernedSqlRunner
    from analyst.tools.schema_index import SchemaIndex
    from analyst.tools.sql import SqlRunner
    from analyst.tracing import setup_tracing

    setup_tracing("retail-analyst-api")
    llm = LLMClient.from_settings()
    sql_llm = None
    if settings.llm_provider == "vllm":  # the fine-tuned adapter answers the SQL role
        sql_llm = LLMClient(base_url=settings.vllm_base_url,
                            api_key=settings.vllm_api_key or "not-needed",
                            model=settings.vllm_sql_model, cache=llm.cache)
    schema, researcher = SchemaIndex(SqlRunner()), Researcher()
    agents: dict[str, tuple[AnswerCache, GovernedSqlRunner]] = {}

    def agent_for(role: str, user: str) -> Agent:
        if role not in agents:
            runner = GovernedSqlRunner(ROLES[role])
            multi = MultiAgent(llm, sql=runner, schema=schema, researcher=researcher,
                               reviewer=True, sql_llm=sql_llm,
                               reviews_enabled=settings.reviews_enabled)
            agents[role] = (AnswerCache(multi), runner)  # one cache per role
        cached, runner = agents[role]
        runner.user = user  # requests are answered one at a time (see the lock below)
        return cached

    return agent_for, llm


def create_app(build: Callable[[], tuple[AgentFor, LLMClient]] = default_build) -> FastAPI:
    state: dict[str, Any] = {}
    sessions: OrderedDict[str, ConversationAgent] = OrderedDict()
    session_roles: dict[str, str] = {}
    lock = threading.Lock()
    counter = make_counter()  # questions per UTC day (the hosted demo's cap)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["agent_for"], state["llm"] = build()
        yield

    app = FastAPI(title="Retail analyst agent", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        llm: LLMClient = state["llm"]
        return {"status": "ok", "model": llm.model, "sessions": len(sessions),
                "reviews_enabled": settings.reviews_enabled,
                "daily_question_cap": settings.demo_daily_questions or None}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "question is empty")
        if req.role not in ROLES:
            raise HTTPException(422, f"unknown role {req.role!r}; one of {sorted(ROLES)}")
        with lock:
            if cap := settings.demo_daily_questions:
                today = datetime.now(tz=UTC).date().isoformat()
                if counter.get(today) >= cap:
                    raise HTTPException(429, f"the demo's daily limit of {cap} questions is "
                                             "reached; it resets at midnight UTC")
                counter.increment(today)
            sid = req.session_id or uuid.uuid4().hex
            if session_roles.get(sid, req.role) != req.role:
                # Memory must not carry what one role saw into another role's answers.
                raise HTTPException(409, "a conversation keeps the role it started with")
            agent = state["agent_for"](req.role, req.user)
            convo = sessions.get(sid)
            if convo is None:
                convo = ConversationAgent(agent, state["llm"])
                sessions[sid], session_roles[sid] = convo, req.role
                while len(sessions) > MAX_SESSIONS:
                    old_sid, _ = sessions.popitem(last=False)
                    session_roles.pop(old_sid, None)
            sessions.move_to_end(sid)
            try:
                trace = convo.ask(question)
            except QuotaExhausted as e:
                raise HTTPException(503, f"model quota exhausted: {e}") from e
        return to_response(sid, trace, req.role)

    @app.delete("/sessions/{session_id}")
    def reset(session_id: str) -> dict[str, bool]:
        with lock:
            existed = sessions.pop(session_id, None) is not None
            session_roles.pop(session_id, None)
        return {"reset": existed}

    return app


app = create_app()
