"""Chat client for open-weight models behind an OpenAI-compatible API.

Ollama (local), Groq (hosted) and vLLM (week 3) all speak the same chat API, so
one client covers them; switching models is a configuration change.

* **Cache.** Every response is stored on disk, keyed by a hash of everything
  that affects it (endpoint, model, messages, tools, sampling settings). A
  rerun of the evaluation costs nothing for unchanged questions, and a run cut
  short by a free tier's daily limit resumes where it stopped.
* **Rate limit.** An optional cap on uncached requests per minute.
* **Tool calls written as text.** Some models, served some ways, put a tool call
  in the message text instead of the structured field (see docs/findings.md,
  F1). If the text parses as a call to one of the offered tools, it is treated
  as that call and marked `recovered`, so evaluations can count how often it
  happens.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from analyst.config import settings
from analyst.tracing import set_output, span

Message = dict[str, Any]
Tool = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    recovered: bool = False  # parsed from message text rather than the structured field


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class ChatResult:
    content: str
    tool_calls: list[ToolCall]
    finish_reason: str
    usage: Usage
    model: str
    latency_s: float  # of the original call, even when served from cache
    cached: bool = False

    def assistant_message(self) -> Message:
        """The message to append to the conversation history."""
        msg: Message = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
            if any(tc.recovered for tc in self.tool_calls):
                msg["content"] = ""  # the text *was* the call; don't repeat it
        return msg


class QuotaExhausted(RuntimeError):
    """The provider kept refusing with 429 after retries (e.g. a free tier's daily cap).

    Not a model failure: evaluation stops without scoring the question, and a
    later rerun resumes from the cache.
    """


class ChatBackend(Protocol):
    """The slice of the OpenAI SDK the client uses (so tests can substitute a fake)."""

    def create(self, **kwargs: Any) -> Any: ...


# --- recovering tool calls from text -------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def recover_tool_calls(text: str, tool_names: set[str]) -> list[ToolCall]:
    """Parse tool calls a model wrote as JSON text.

    Accepts one JSON object, a JSON list of objects, or one object per line, each
    shaped like {"name": ..., "arguments": {...}} ("parameters" is accepted too).
    Returns [] unless *every* object is a call to an offered tool, so ordinary
    prose or JSON answers are never mistaken for calls.
    """
    body = text.strip()
    if m := _FENCE.match(body):
        body = m.group(1)
    if not body or body[0] not in "[{":
        return []
    candidates: list[Any]
    try:
        parsed = json.loads(body)
        candidates = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        try:
            candidates = [json.loads(line) for line in body.splitlines() if line.strip()]
        except json.JSONDecodeError:
            return []
    calls = []
    for i, obj in enumerate(candidates):
        if not isinstance(obj, dict) or obj.get("name") not in tool_names:
            return []
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return []
        if not isinstance(args, dict):
            return []
        calls.append(
            ToolCall(id=f"recovered_{i}", name=obj["name"], arguments=args, recovered=True)
        )
    return calls


# --- cache and rate limit ------------------------------------------------------------


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        canonical = json.dumps(request, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(p)  # atomic: a crash never leaves a half-written entry


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            time.sleep(delay)


# --- client --------------------------------------------------------------------------


@dataclass
class LLMClient:
    base_url: str
    api_key: str
    model: str
    cache: DiskCache | None = None
    limiter: RateLimiter = field(default_factory=lambda: RateLimiter(0))
    backend: ChatBackend | None = None
    max_retries: int = 8  # per-minute token caps clear within seconds; give them room
    max_wait_s: float = 90.0  # a longer advised wait means a daily cap: stop, resume later
    timeout_s: float = 300.0
    sleep: Any = time.sleep  # replaceable in tests

    @classmethod
    def from_settings(cls) -> LLMClient:
        base_url, api_key, model = settings.llm_endpoint()
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            cache=DiskCache(settings.resolved_cache_dir()),
            limiter=RateLimiter(settings.llm_requests_per_minute),
        )

    def _backend(self) -> ChatBackend:
        if self.backend is None:
            from openai import OpenAI

            sdk = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                max_retries=0,  # retried in _create_with_retries, outside the latency timer
                timeout=self.timeout_s,
            )
            self.backend = cast(ChatBackend, sdk.chat.completions)
        return self.backend

    def chat(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort is not None:
            # For reasoning models (gpt-oss): hidden reasoning counts against max_tokens.
            # Only sent when set, so the cache keys of all other requests are unchanged.
            request["reasoning_effort"] = reasoning_effort
        if tools:
            request["tools"] = tools
        key = DiskCache.key({"base_url": self.base_url, **request})
        with span(
            "llm.chat", "LLM", input_value=messages, **{"llm.model_name": self.model}
        ) as s:
            if self.cache and (hit := self.cache.get(key)):
                result = self._from_dict(hit, cached=True)
            else:
                response, latency = self._create_with_retries(request)
                result = self._parse(response, tools, latency)
                if self.cache:
                    self.cache.put(key, self._to_dict(result))
            s.set_attribute("llm.cached", result.cached)
            s.set_attribute("llm.latency_s", result.latency_s)
            s.set_attribute("llm.token_count.prompt", result.usage.input_tokens)
            s.set_attribute("llm.token_count.completion", result.usage.output_tokens)
            s.set_attribute("llm.tool_calls_recovered", sum(t.recovered for t in result.tool_calls))
            calls = [asdict(t) for t in result.tool_calls]
            set_output(s, {"content": result.content, "tool_calls": calls})
        return result

    def _create_with_retries(self, request: dict[str, Any]) -> tuple[Any, float]:
        """Call the backend, retrying rate limits and transient errors.

        Retries are done here rather than in the SDK so that latency covers only the
        attempt that succeeded: time spent waiting out a rate limit is not model time.
        A 429 whose wait would exceed `max_wait_s` (a daily cap rather than a
        per-minute one) raises QuotaExhausted at once.
        """
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            started = time.monotonic()
            try:
                return self._backend().create(**request), time.monotonic() - started
            except Exception as e:
                status = getattr(e, "status_code", None)
                transient = status == 429 or (status is not None and status >= 500) or (
                    status is None and type(e).__name__ in ("APIConnectionError", "APITimeoutError")
                )
                if not transient:
                    raise
                wait = _retry_after(e) or min(60.0, 2.0**attempt)
                if status == 429 and (wait > self.max_wait_s or attempt == self.max_retries):
                    msg = f"{self.model}: rate limited, retry after {wait:.0f}s"
                    raise QuotaExhausted(msg) from e
                if attempt == self.max_retries:
                    raise
                self.sleep(wait)
        raise AssertionError("unreachable")

    def _parse(self, response: Any, tools: list[Tool] | None, latency: float) -> ChatResult:
        choice = response.choices[0]
        msg = choice.message
        content = msg.content or ""
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=_loads_args(tc.function.arguments))
            for tc in (msg.tool_calls or [])
        ]
        if not calls and tools:
            calls = recover_tool_calls(content, {t["function"]["name"] for t in tools})
        usage = response.usage
        return ChatResult(
            content=content,
            tool_calls=calls,
            finish_reason=choice.finish_reason or "",
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            model=getattr(response, "model", None) or self.model,
            latency_s=round(latency, 3),
        )

    @staticmethod
    def _to_dict(r: ChatResult) -> dict[str, Any]:
        d = asdict(r)
        d.pop("cached")
        return d

    @staticmethod
    def _from_dict(d: dict[str, Any], cached: bool) -> ChatResult:
        return ChatResult(
            content=d["content"],
            tool_calls=[ToolCall(**tc) for tc in d["tool_calls"]],
            finish_reason=d["finish_reason"],
            usage=Usage(**d["usage"]),
            model=d["model"],
            latency_s=d["latency_s"],
            cached=cached,
        )


def _retry_after(e: Exception) -> float | None:
    """Seconds the server asked us to wait, from the Retry-After header if present."""
    response = getattr(e, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _loads_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_unparsed": raw}  # surfaced to the agent as a tool error
    return value if isinstance(value, dict) else {"_unparsed": raw}
