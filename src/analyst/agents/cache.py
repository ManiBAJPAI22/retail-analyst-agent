"""Answer cache: a repeated question is answered from memory instead of the agents.

Wraps any agent. The key is the question normalised (case, spacing, trailing
punctuation), and with conversation memory in front of it the question it
sees is already standalone, so "And in 2001?" after a 2002 question hits the
same entry as asking about 2001 directly. Only finished answers are kept, for
a limited time and number, least recently used first out.

In the API each role has its own agent and so its own cache: an answer
computed under one role's data is never served to another role.
"""

from __future__ import annotations

import copy
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from analyst.agents.baseline import Trace
from analyst.agents.memory import Agent

_SPACE = re.compile(r"\s+")


def normalise(question: str) -> str:
    return _SPACE.sub(" ", question.strip().lower()).rstrip(" ?.!")


@dataclass
class _Entry:
    trace: Trace
    stored_at: float


class AnswerCache:
    def __init__(self, agent: Agent, max_entries: int = 256, ttl_s: float = 600.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.agent = agent
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.clock = clock
        self._store: OrderedDict[str, _Entry] = OrderedDict()
        self.hits = self.misses = 0

    def run(self, question: str) -> Trace:
        key = normalise(question)
        entry = self._store.get(key)
        if entry is not None and self.clock() - entry.stored_at <= self.ttl_s:
            self._store.move_to_end(key)
            self.hits += 1
            trace = copy.deepcopy(entry.trace)
            trace.question = question
            trace.notes["answer_cache"] = "hit"
            # Nothing was computed: no model or tool time, and no model calls.
            trace.llm_calls = trace.cached_calls = 0
            trace.llm_seconds = trace.tool_seconds = trace.wall_seconds = 0.0
            return trace
        self.misses += 1
        trace = self.agent.run(question)
        trace.notes["answer_cache"] = "miss"
        if trace.stop_reason == "answer":
            self._store[key] = _Entry(copy.deepcopy(trace), self.clock())
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return trace
