"""Conversation memory: turn follow-up questions into standalone ones.

"How many Electronics returns in 2002?" then "And in 2001?": the second
question means nothing on its own. Before a follow-up reaches the agent graph,
one short model call rewrites it into a standalone question using the recent
turns. The graph itself is unchanged.

Guards, from how the small local model behaves:

* only questions that look like follow-ups are rewritten (code decides, from
  cues such as "and ...", "what about ...", "it", "those", or very short
  questions), so a standalone question is never altered;
* a rewrite that is empty, looks like SQL, or is much longer than the context
  justifies is rejected, and the original question is used (counted).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from analyst.agents.baseline import Trace
from analyst.llm.client import LLMClient
from analyst.tracing import set_output, span

REWRITE_SYSTEM = """\
Rewrite the user's latest question as one standalone question, using the
conversation for anything it leaves out (the measure, product, year, place).
Keep everything the latest question changes. Return only the question.
"""

_FOLLOW_UP = re.compile(
    r"^\s*(and|also|what about|how about|same|now|then|but)\b|"
    r"\b(it|its|that|those|these|them|this one|the same|instead|as well)\b",
    re.I,
)
_SQLISH = re.compile(r"\b(select|from|where|group by)\b.*\b(from|by)\b", re.I | re.S)
_CODE = re.compile(r"```.*?```", re.S)
MAX_SHORT_WORDS = 6


def looks_like_follow_up(question: str) -> bool:
    words = question.split()
    return bool(_FOLLOW_UP.search(question)) or len(words) <= MAX_SHORT_WORDS


@dataclass
class Turn:
    question: str
    standalone: str
    answer: str


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)
    keep: int = 3  # recent turns shown to the rewriter

    def context(self) -> str:
        lines = []
        for t in self.turns[-self.keep :]:
            answer = " ".join(_CODE.sub(" ", t.answer).split())[:300]
            lines.append(f"User: {t.standalone}\nAnalyst: {answer}")
        return "\n\n".join(lines)


class Agent(Protocol):
    def run(self, question: str) -> Trace: ...


def acceptable_rewrite(rewrite: str, question: str, context: str) -> bool:
    if not rewrite or _SQLISH.search(rewrite):
        return False
    return len(rewrite) <= len(question) + len(context) and len(rewrite.split()) <= 60


class ConversationAgent:
    """Wraps an agent; keeps the conversation and resolves follow-ups."""

    def __init__(self, agent: Agent, llm: LLMClient, memory: bool = True) -> None:
        self.agent = agent
        self.llm = llm
        self.memory = memory
        self.conversation = Conversation()

    def reset(self) -> None:
        self.conversation = Conversation()

    def standalone(self, question: str) -> tuple[str, dict[str, Any]]:
        """The question to send to the agent, and what happened, for the trace."""
        info: dict[str, Any] = {"rewritten": False, "rewrite_rejected": False}
        if not self.memory or not self.conversation.turns or not looks_like_follow_up(question):
            return question, info
        context = self.conversation.context()
        with span("memory.rewrite", "CHAIN", input_value={"question": question,
                                                          "context": context}) as s:
            reply = self.llm.chat(
                [
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user", "content":
                     f"Conversation:\n{context}\n\nLatest question: {question}"},
                ],
                max_tokens=120,
            )
            rewrite = reply.content.strip().strip('"').splitlines()[0].strip() \
                if reply.content.strip() else ""
            ok = acceptable_rewrite(rewrite, question, context)
            set_output(s, rewrite, ok=ok)
        info["rewrite_llm"] = reply
        if not ok:
            info["rewrite_rejected"] = True
            return question, info
        info["rewritten"] = True
        return rewrite if rewrite.endswith("?") else rewrite + "?", info

    def ask(self, question: str) -> Trace:
        standalone, info = self.standalone(question)
        trace = self.agent.run(standalone)
        if reply := info.pop("rewrite_llm", None):
            trace.llm_calls += 1
            trace.cached_calls += reply.cached
            trace.input_tokens += reply.usage.input_tokens
            trace.output_tokens += reply.usage.output_tokens
            trace.llm_seconds += reply.latency_s
        trace.question = question
        trace.notes.update({"standalone_question": standalone, **info})
        self.conversation.turns.append(Turn(question, standalone, trace.answer))
        return trace
