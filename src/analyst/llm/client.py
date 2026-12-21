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
    max_retries: int = 5
    timeout_s: float = 300.0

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
                max_retries=self.max_retries,  # retries 429 / 5xx with backoff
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
    ) -> ChatResult:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            request["tools"] = tools
        key = DiskCache.key({"base_url": self.base_url, **request})
        if self.cache and (hit := self.cache.get(key)):
            return self._from_dict(hit, cached=True)

        self.limiter.wait()
        started = time.monotonic()
        response = self._backend().create(**request)
        latency = time.monotonic() - started
        result = self._parse(response, tools, latency)
        if self.cache:
            self.cache.put(key, self._to_dict(result))
        return result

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


def _loads_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_unparsed": raw}  # surfaced to the agent as a tool error
    return value if isinstance(value, dict) else {"_unparsed": raw}
