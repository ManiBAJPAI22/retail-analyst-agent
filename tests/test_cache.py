"""Answer cache: hits return the stored answer and cost nothing; expiry, eviction, failures."""

from __future__ import annotations

from analyst.agents.baseline import Trace
from analyst.agents.cache import AnswerCache, normalise


class CountingAgent:
    def __init__(self, stop: str = "answer") -> None:
        self.calls: list[str] = []
        self.stop = stop

    def run(self, question: str) -> Trace:
        self.calls.append(question)
        t = Trace(question=question, answer=f"answer {len(self.calls)}", stop_reason=self.stop)
        t.llm_calls, t.llm_seconds, t.tool_seconds = 3, 9.0, 1.0
        return t


def test_normalise() -> None:
    assert normalise("  How many RETURNS in 2001? ") == normalise("how many  returns in 2001")


def test_repeat_is_served_from_cache_at_no_cost() -> None:
    agent = CountingAgent()
    cache = AnswerCache(agent)
    first = cache.run("How many returns in 2001?")
    second = cache.run("how many returns in 2001")
    assert agent.calls == ["How many returns in 2001?"]
    assert second.answer == first.answer and second.question == "how many returns in 2001"
    assert (first.notes["answer_cache"], second.notes["answer_cache"]) == ("miss", "hit")
    assert second.llm_calls == 0 and second.latency_seconds == 0.0 and first.latency_seconds == 10.0
    assert (cache.hits, cache.misses) == (1, 1)


def test_entries_expire_and_the_oldest_is_evicted() -> None:
    now = [0.0]
    agent = CountingAgent()
    cache = AnswerCache(agent, max_entries=2, ttl_s=60, clock=lambda: now[0])
    cache.run("a")
    now[0] = 61
    cache.run("a")  # expired: computed again
    cache.run("b")
    cache.run("c")  # evicts the least recently used ("a")
    cache.run("a")
    assert agent.calls == ["a", "a", "b", "c", "a"]


def test_failed_runs_are_not_cached() -> None:
    agent = CountingAgent(stop="error")
    cache = AnswerCache(agent)
    cache.run("q")
    cache.run("q")
    assert agent.calls == ["q", "q"]
