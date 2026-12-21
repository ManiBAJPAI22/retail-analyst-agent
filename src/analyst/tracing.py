"""Tracing: send each question's steps to a local Phoenix UI.

Spans follow the OpenInference conventions Phoenix renders natively: one AGENT
span per question, an LLM span per model call (including calls replayed from
the cache, marked `llm.cached`), and a TOOL span per tool call with its input
and output.

Tracing is off unless PHOENIX_COLLECTOR_ENDPOINT is set (for example
http://127.0.0.1:6006). With it off, the span helpers are no-ops, so the agent
and tests run the same with or without a Phoenix server.
"""

from __future__ import annotations

import atexit
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from analyst.config import settings

_configured = False
tracer = trace.get_tracer("analyst")


def setup_tracing(project: str = "retail-analyst-agent") -> bool:
    """Export spans to Phoenix if an endpoint is configured. Returns True if enabled."""
    global _configured
    endpoint = settings.phoenix_collector_endpoint.rstrip("/")
    if _configured or not endpoint:
        return _configured
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create(
            {"service.name": "retail-analyst-agent", "openinference.project.name": project}
        )
    )
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
    )
    trace.set_tracer_provider(provider)
    atexit.register(provider.shutdown)  # flush buffered spans on exit
    _configured = True
    return True


def _json(value: Any, limit: int = 20_000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


@contextmanager
def span(name: str, kind: str, input_value: Any = None, **attributes: Any) -> Iterator[Span]:
    """A span of an OpenInference kind: AGENT, LLM, TOOL or CHAIN."""
    with tracer.start_as_current_span(name) as s:
        s.set_attribute("openinference.span.kind", kind)
        if input_value is not None:
            s.set_attribute("input.value", _json(input_value))
            s.set_attribute("input.mime_type", "application/json")
        for key, value in attributes.items():
            if value is not None:
                plain = isinstance(value, str | int | float | bool)
                s.set_attribute(key, value if plain else _json(value))
        try:
            yield s
        except BaseException as e:
            s.set_status(Status(StatusCode.ERROR, str(e)[:500]))
            raise


def set_output(s: Span, value: Any, ok: bool = True) -> None:
    s.set_attribute("output.value", _json(value))
    s.set_attribute("output.mime_type", "application/json")
    if not ok:
        s.set_status(Status(StatusCode.ERROR, "tool reported an error"))
