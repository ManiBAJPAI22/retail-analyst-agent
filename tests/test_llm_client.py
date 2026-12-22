"""LLM client: tool-call recovery (finding F1), caching, parsing. No network."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

from analyst.llm.client import DiskCache, LLMClient, RateLimiter, recover_tool_calls

NAMES = {"run_sql", "search_reviews"}
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in NAMES]


# --- recovery of tool calls written as text (docs/findings.md, F1) -------------------


def test_recovers_the_exact_f1_output() -> None:
    text = '{"name": "run_sql", "arguments": {"sql": "SELECT COUNT(*) FROM store_returns"}}'
    [call] = recover_tool_calls(text, NAMES)
    assert call.name == "run_sql" and call.recovered
    assert call.arguments == {"sql": "SELECT COUNT(*) FROM store_returns"}


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}\n```',
        '{"name": "run_sql", "parameters": {"sql": "SELECT 1"}}',
        '{"name": "run_sql", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}',
    ],
)
def test_recovers_common_variants(text: str) -> None:
    [call] = recover_tool_calls(text, NAMES)
    assert call.arguments == {"sql": "SELECT 1"}


def test_recovers_several_calls_one_per_line() -> None:
    text = (
        '{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}\n'
        '{"name": "search_reviews", "arguments": {"query": "battery"}}'
    )
    calls = recover_tool_calls(text, NAMES)
    assert [c.name for c in calls] == ["run_sql", "search_reviews"]
    assert len({c.id for c in calls}) == 2


@pytest.mark.parametrize(
    "text",
    [
        "Returns rose 12% in Q3.",  # prose answer
        '{"total_returns": 28704}',  # JSON answer, not a call
        '{"name": "drop_tables", "arguments": {}}',  # tool that was not offered
        '{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}\nThe answer is 1.',  # mixed
        "",
    ],
)
def test_does_not_mistake_answers_for_calls(text: str) -> None:
    assert recover_tool_calls(text, NAMES) == []


# --- client behaviour with a fake backend ---------------------------------------------


class FakeBackend:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return self.replies[len(self.requests) - 1]


def _reply(content: str = "", tool_calls: list[Any] | None = None) -> Any:
    msg = NS(content=content, tool_calls=tool_calls)
    return NS(
        choices=[NS(message=msg, finish_reason="stop")],
        usage=NS(prompt_tokens=100, completion_tokens=20),
        model="fake",
    )


def _client(tmp_path: Path, replies: list[Any]) -> tuple[LLMClient, FakeBackend]:
    backend = FakeBackend(replies)
    client = LLMClient("http://x", "k", "fake", cache=DiskCache(tmp_path), backend=backend)
    return client, backend


def test_structured_tool_calls_are_parsed(tmp_path: Path) -> None:
    tc = NS(id="c1", function=NS(name="run_sql", arguments=json.dumps({"sql": "SELECT 1"})))
    client, _ = _client(tmp_path, [_reply(tool_calls=[tc])])
    r = client.chat([{"role": "user", "content": "q"}], tools=TOOLS)
    assert r.tool_calls[0].arguments == {"sql": "SELECT 1"}
    assert not r.tool_calls[0].recovered
    assert r.usage.input_tokens == 100


def test_text_call_is_recovered_and_history_message_carries_it(tmp_path: Path) -> None:
    text = '{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}'
    client, _ = _client(tmp_path, [_reply(content=text)])
    r = client.chat([{"role": "user", "content": "q"}], tools=TOOLS)
    assert r.tool_calls[0].recovered
    msg = r.assistant_message()
    assert msg["content"] == "" and msg["tool_calls"][0]["function"]["name"] == "run_sql"


def test_no_recovery_when_no_tools_were_offered(tmp_path: Path) -> None:
    text = '{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}'
    client, _ = _client(tmp_path, [_reply(content=text)])
    assert client.chat([{"role": "user", "content": "q"}]).tool_calls == []


def test_second_identical_request_is_served_from_cache(tmp_path: Path) -> None:
    client, backend = _client(tmp_path, [_reply(content="hello")])
    msgs = [{"role": "user", "content": "q"}]
    first = client.chat(msgs, tools=TOOLS)
    second = client.chat(msgs, tools=TOOLS)
    assert len(backend.requests) == 1
    assert not first.cached and second.cached
    assert second.content == "hello" and second.latency_s == first.latency_s


def test_cache_key_changes_with_any_input(tmp_path: Path) -> None:
    client, backend = _client(tmp_path, [_reply(content="a"), _reply(content="b")])
    client.chat([{"role": "user", "content": "q1"}])
    client.chat([{"role": "user", "content": "q2"}])
    assert len(backend.requests) == 2


def test_rate_limiter_spaces_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("analyst.llm.client.time.sleep", sleeps.append)
    limiter = RateLimiter(per_minute=60)  # one per second
    for _ in range(3):
        limiter.wait()
    # sleep is stubbed, so the clock stands still: calls get slots at 0s, 1s and 2s.
    assert [round(s) for s in sleeps] == [1, 2]
    RateLimiter(0).wait()  # no cap: returns immediately


# --- retries and quota ----------------------------------------------------------------


class Http429(Exception):
    def __init__(self, retry_after: str | None) -> None:
        super().__init__("429 Too Many Requests")
        self.status_code = 429
        self.response = NS(headers={"retry-after": retry_after} if retry_after else {})


class FlakyBackend(FakeBackend):
    """Raises the given errors first, then replies normally."""

    def __init__(self, errors: list[Exception], reply: Any) -> None:
        super().__init__([reply])
        self.errors = errors
        self.attempts = 0

    def create(self, **kwargs: Any) -> Any:
        self.attempts += 1
        if self.errors:
            raise self.errors.pop(0)
        return super().create(**kwargs)


def test_short_rate_limit_is_waited_out_and_not_counted_as_latency(tmp_path: Path) -> None:
    from analyst.llm.client import QuotaExhausted  # noqa: F401  (imported for clarity)

    waits: list[float] = []
    backend = FlakyBackend([Http429("3"), Http429("2")], _reply(content="ok"))
    client = LLMClient("http://x", "k", "m", backend=backend, sleep=waits.append)
    r = client.chat([{"role": "user", "content": "q"}])
    assert r.content == "ok" and backend.attempts == 3
    assert waits == [3.0, 2.0]  # honoured Retry-After
    assert r.latency_s < 1.0  # the waits are not model time


def test_long_rate_limit_means_quota_exhausted(tmp_path: Path) -> None:
    from analyst.llm.client import QuotaExhausted

    backend = FlakyBackend([Http429("3600")], _reply(content="never"))
    client = LLMClient("http://x", "k", "m", backend=backend, sleep=lambda s: None)
    with pytest.raises(QuotaExhausted):
        client.chat([{"role": "user", "content": "q"}])
    assert backend.attempts == 1  # no point retrying a daily cap


def test_non_transient_errors_are_not_retried() -> None:
    err = ValueError("bad request")
    backend = FlakyBackend([err], _reply(content="never"))
    client = LLMClient("http://x", "k", "m", backend=backend, sleep=lambda s: None)
    with pytest.raises(ValueError):
        client.chat([{"role": "user", "content": "q"}])
    assert backend.attempts == 1


def test_reasoning_effort_is_sent_only_when_set_and_keys_the_cache(tmp_path: Path) -> None:
    client, backend = _client(tmp_path, [_reply("a"), _reply("b")])
    msgs = [{"role": "user", "content": "hi"}]
    client.chat(msgs)  # type: ignore[arg-type]
    client.chat(msgs, reasoning_effort="low")  # type: ignore[arg-type]
    assert "reasoning_effort" not in backend.requests[0]
    assert backend.requests[1]["reasoning_effort"] == "low"
    # Different requests, different cache entries; repeats replay without a call.
    assert client.chat(msgs).content == "a"  # type: ignore[arg-type]
    assert client.chat(msgs, reasoning_effort="low").content == "b"  # type: ignore[arg-type]
    assert len(backend.requests) == 2
