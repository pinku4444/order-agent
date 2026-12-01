"""OpenTelemetry setup. Spans go to Phoenix over OTLP (when configured) and to a JSONL file that
the report command reads. Attribute names follow OpenInference conventions so Phoenix renders
LLM / TOOL / AGENT spans natively, plus ``gen_ai.*`` names for other OTel back ends."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Tracer

from refund_agent.config import Settings
from refund_agent.observability.redaction import redact

TRACER_NAME = "refund_agent"
_provider: TracerProvider | None = None
_lock = threading.Lock()

# attribute keys
KIND = "openinference.span.kind"
INPUT = "input.value"
OUTPUT = "output.value"
RUN_ID = "run.id"
RETRY_ATTEMPT = "retry.attempt"
LATENCY_MS = "latency_ms"


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON object per finished span. Thread-safe; good for local analysis and CI."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            if ctx is None:
                continue
            lines.append(
                json.dumps(
                    {
                        "name": s.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                        "start_ns": s.start_time,
                        "end_ns": s.end_time,
                        "status": s.status.status_code.name,
                        "attributes": dict(s.attributes or {}),
                    },
                    default=str,
                )
            )
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def setup_tracing(settings: Settings, *, extra_exporter: SpanExporter | None = None) -> TracerProvider:
    """Install the global tracer provider once per process."""
    global _provider
    with _lock:
        if _provider is not None:
            if extra_exporter is not None:
                _provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
            return _provider
        provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
        if settings.otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint)))
        if settings.traces_file:
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(settings.traces_file)))
        if extra_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
        trace.set_tracer_provider(provider)
        _provider = provider
        _maybe_autoinstrument(provider)
        return provider


def _maybe_autoinstrument(provider: TracerProvider) -> None:
    """Optional: OpenInference LangChain auto-instrumentation (``uv sync --extra autotrace``).
    Off unless installed, because our own spans already cover every model and tool call."""
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
    except ImportError:
        return
    LangChainInstrumentor().instrument(tracer_provider=provider)


def shutdown_tracing() -> None:
    if _provider is not None:
        _provider.force_flush()


def get_tracer() -> Tracer:
    return trace.get_tracer(TRACER_NAME)


def to_attr(value: Any, limit: int = 4000) -> str:
    """Serialise a value for a span attribute: JSON, PII-redacted, truncated."""
    try:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = repr(value)
    text = redact(text)
    return text if len(text) <= limit else text[:limit] + "…[truncated]"
