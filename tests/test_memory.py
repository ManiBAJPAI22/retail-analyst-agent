"""Conversation memory: when follow-ups are rewritten, and what the agent receives."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analyst.agents.baseline import Trace
from analyst.agents.memory import ConversationAgent, acceptable_rewrite, looks_like_follow_up
from tests.test_planner_graph import ScriptedLLM


class RecordingAgent:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def run(self, question: str) -> Trace:
        self.asked.append(question)
        return Trace(question=question, answer=f"Answer to: {question}\n```sql\nSELECT 1\n```",
                     stop_reason="answer")


FOLLOW_UPS = [
    "And in 2001?", "What about Home?", "How about web sales?", "Same for televisions?",
    "How many return records did it have in 2001?", "And for mattresses?", "Only Texas?",
]
STANDALONE = [
    "Which 5 customer states generated the most web sales revenue in 2001?",
    "What was the total store return amount for bedding in 2001?",
]


@pytest.mark.parametrize("q", FOLLOW_UPS)
def test_follow_ups_are_recognised(q: str) -> None:
    assert looks_like_follow_up(q)


@pytest.mark.parametrize("q", STANDALONE)
def test_standalone_questions_are_not(q: str) -> None:
    assert not looks_like_follow_up(q)


def test_first_question_is_never_rewritten() -> None:
    llm = ScriptedLLM([])
    agent = RecordingAgent()
    ConversationAgent(agent, llm).ask("And in 2001?")  # type: ignore[arg-type]
    assert agent.asked == ["And in 2001?"] and llm.seen == []


def test_follow_up_is_rewritten_with_context_and_raw_question_kept_in_trace() -> None:
    llm = ScriptedLLM(["How many Electronics store return records were there in 2001"])
    agent = RecordingAgent()
    conv = ConversationAgent(agent, llm)  # type: ignore[arg-type]
    conv.ask("How many Electronics store return records were there in 2002?")
    trace = conv.ask("And in 2001?")
    assert agent.asked[-1] == "How many Electronics store return records were there in 2001?"
    assert trace.question == "And in 2001?" and trace.notes["rewritten"] is True
    prompt = llm.seen[0][-1]["content"]
    assert "2002" in prompt and "SELECT 1" not in prompt  # context without SQL blocks
    assert trace.llm_calls == 1


def test_standalone_question_mid_conversation_is_sent_unchanged() -> None:
    llm = ScriptedLLM([])
    agent = RecordingAgent()
    conv = ConversationAgent(agent, llm)  # type: ignore[arg-type]
    conv.ask("How many Electronics store return records were there in 2002?")
    q = "What was the total store return amount for bedding in 2001?"
    conv.ask(q)
    assert agent.asked[-1] == q and llm.seen == []


def test_sql_rewrite_is_rejected_and_the_raw_question_used() -> None:
    llm = ScriptedLLM(["SELECT count(*) FROM store_returns WHERE d_year = 2001 GROUP BY 1"])
    agent = RecordingAgent()
    conv = ConversationAgent(agent, llm)  # type: ignore[arg-type]
    conv.ask("How many Electronics store return records were there in 2002?")
    trace = conv.ask("And in 2001?")
    assert agent.asked[-1] == "And in 2001?" and trace.notes["rewrite_rejected"] is True


def test_memory_off_sends_follow_ups_as_they_are() -> None:
    llm = ScriptedLLM([])
    agent = RecordingAgent()
    conv = ConversationAgent(agent, llm, memory=False)  # type: ignore[arg-type]
    conv.ask("How many Electronics store return records were there in 2002?")
    conv.ask("And in 2001?")
    assert agent.asked[-1] == "And in 2001?" and llm.seen == []


def test_acceptable_rewrite_bounds() -> None:
    assert acceptable_rewrite("How many in 2001?", "And in 2001?", "context " * 5)
    assert not acceptable_rewrite("", "And in 2001?", "ctx")
    assert not acceptable_rewrite("word " * 200, "And?", "ctx " * 300)


CONVERSATIONS = Path(__file__).resolve().parents[1] / "eval" / "conversations.jsonl"


def test_conversation_file_is_well_formed_and_follow_ups_look_like_follow_ups() -> None:
    convs = [json.loads(line) for line in CONVERSATIONS.read_text().splitlines()]
    assert len(convs) == 8
    for c in convs:
        assert len(c["turns"]) >= 2
        for t in c["turns"][1:]:
            assert "resolved" in t and looks_like_follow_up(t["question"])
