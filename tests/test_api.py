"""The demo API: response shape, sessions and follow-ups, errors. No model or data needed."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from analyst.agents.baseline import Step, Trace
from analyst.api.app import create_app
from analyst.llm.client import QuotaExhausted
from analyst.tools.sql import SqlResult
from tests.test_planner_graph import ScriptedLLM

REVIEW = {"review_id": "ELEC-0000000000aa", "rating": 2.0, "title": "Broke fast",
          "text": "Stopped working after a week.", "product_title": "Earbuds",
          "tpcds_class": "portable", "source_category": "Electronics"}


class FakeAgent:
    def __init__(self, fail: bool = False) -> None:
        self.asked: list[str] = []
        self.fail = fail

    def run(self, question: str) -> Trace:
        if self.fail:
            raise QuotaExhausted("daily cap")
        self.asked.append(question)
        rows = [[f"class{i}", i] for i in range(60)]
        answer = ("Portable leads with 59 returns [ELEC-0000000000aa], "
                  "see also [HOME-0000000000bb].\n\n```sql\nSELECT 1\n```")
        trace = Trace(question=question, answer=answer, stop_reason="answer")
        trace.sql_runs = [SqlResult("SELECT bad", error="Binder Error"),
                          SqlResult("SELECT 1", columns=["class", "n"], rows=rows)]
        trace.steps = [Step("review", {"round": 0}, "unsupported number 59; label x", False, False),
                       Step("review", {"round": 1}, "ok", True, False)]
        trace.notes = {"review_initial_ok": False, "review_final_ok": True}
        trace.evidence = {REVIEW["review_id"]: dict(REVIEW)}
        trace.llm_calls, trace.llm_seconds, trace.tool_seconds = 4, 3.0, 0.5
        return trace


class NamedLLM(ScriptedLLM):
    model = "fake-7b"


def client(agent: FakeAgent, replies: list[str] | None = None) -> TestClient:
    llm = NamedLLM(replies or [])
    return TestClient(create_app(build=lambda: (lambda role, user: agent, llm)))  # type: ignore[arg-type,return-value]


def test_ask_returns_prose_sql_table_citations_and_reviewer() -> None:
    with client(FakeAgent()) as c:
        body: dict[str, Any] = c.post("/ask", json={"question": "Top returned class?"}).json()
    assert body["answer"].endswith("[HOME-0000000000bb].")  # SQL block removed from prose
    assert body["sql"] == "SELECT 1" and body["sql_attempts"] == 2
    assert body["result"]["columns"] == ["class", "n"]
    assert len(body["result"]["rows"]) == 50 and body["result"]["total_rows"] == 60
    assert [r["review_id"] for r in body["cited_reviews"]] == ["ELEC-0000000000aa"]
    assert body["cited_reviews"][0]["text"] == "Stopped working after a week."
    assert body["unknown_citations"] == ["HOME-0000000000bb"]
    assert body["reviewer"] == {"ran": True, "initial_ok": False, "final_ok": True,
                                "rounds": 2, "issues": []}
    assert body["latency_seconds"] == 3.5 and body["session_id"]


def test_session_keeps_conversation_for_follow_ups() -> None:
    agent = FakeAgent()
    rewrite = "How many Electronics store return records were there in 2001"
    with client(agent, [rewrite]) as c:
        sid = c.post("/ask", json={"question": "How many Electronics store return "
                                               "records were there in 2002?"}).json()["session_id"]
        body = c.post("/ask", json={"question": "And in 2001?", "session_id": sid}).json()
        fresh = c.post("/ask", json={"question": "And in 2003?"}).json()
    assert body["rewritten"] is True and body["standalone_question"] == rewrite + "?"
    assert agent.asked[1] == rewrite + "?"
    assert fresh["rewritten"] is False and fresh["session_id"] != sid  # new session, no context


def test_reset_forgets_the_conversation() -> None:
    with client(FakeAgent()) as c:
        sid = c.post("/ask", json={"question": "How many Electronics returns in 2002?"}
                     ).json()["session_id"]
        assert c.delete(f"/sessions/{sid}").json() == {"reset": True}
        body = c.post("/ask", json={"question": "And in 2001?", "session_id": sid}).json()
    assert body["rewritten"] is False  # no earlier turn to resolve against


def test_blank_and_overlong_questions_are_rejected() -> None:
    with client(FakeAgent()) as c:
        assert c.post("/ask", json={"question": "   "}).status_code == 422
        assert c.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_quota_exhaustion_is_a_503() -> None:
    with client(FakeAgent(fail=True)) as c:
        r = c.post("/ask", json={"question": "Top returned class?"})
    assert r.status_code == 503 and "quota" in r.json()["detail"]


def test_health_reports_model() -> None:
    with client(FakeAgent()) as c:
        assert c.get("/health").json() == {"status": "ok", "model": "fake-7b", "sessions": 0,
                                           "reviews_enabled": True, "daily_question_cap": None}


def test_role_and_user_reach_the_agent_and_unknown_roles_are_refused() -> None:
    seen: list[tuple[str, str]] = []
    agent = FakeAgent()

    def agent_for(role: str, user: str) -> FakeAgent:
        seen.append((role, user))
        return agent

    with TestClient(create_app(build=lambda: (agent_for, NamedLLM([])))) as c:  # type: ignore[arg-type,return-value]
        body = c.post("/ask", json={"question": "Top returned class?", "user": "ana",
                                    "role": "manager_tx"}).json()
        default = c.post("/ask", json={"question": "Top returned class?"}).json()
        bad = c.post("/ask", json={"question": "Top returned class?", "role": "root"})
    assert body["role"] == "manager_tx" and default["role"] == "analyst"
    assert seen == [("manager_tx", "ana"), ("analyst", "anonymous")]
    assert bad.status_code == 422 and "unknown role" in bad.json()["detail"]


def test_a_conversation_keeps_its_role() -> None:
    with client(FakeAgent(), ["Top returned class in 2001"]) as c:  # the follow-up's rewrite
        sid = c.post("/ask", json={"question": "Top returned class?", "role": "admin"}
                     ).json()["session_id"]
        switched = c.post("/ask", json={"question": "And in 2001?", "session_id": sid,
                                        "role": "analyst"})
        same = c.post("/ask", json={"question": "And in 2001?", "session_id": sid,
                                    "role": "admin"})
    assert switched.status_code == 409 and same.status_code == 200


def test_daily_question_cap(monkeypatch: Any) -> None:
    from analyst.config import settings

    monkeypatch.setattr(settings, "demo_daily_questions", 2)
    with client(FakeAgent()) as c:
        codes = [c.post("/ask", json={"question": f"Top returned class {i}?"}).status_code
                 for i in range(3)]
        last = c.post("/ask", json={"question": "Top returned class?"})
    assert codes == [200, 200, 429] and "daily limit of 2" in last.json()["detail"]


def test_daily_counter_forgets_old_days() -> None:
    from analyst.api.app import DailyCounter

    c = DailyCounter()
    c.increment("2026-12-22")
    c.increment("2026-12-22")
    c.increment("2026-12-23")
    assert (c.get("2026-12-22"), c.get("2026-12-23")) == (0, 1)
