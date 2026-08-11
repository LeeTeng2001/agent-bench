from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def telemetry_disabled() -> bool:
    return (
        os.getenv("OTEL_SDK_DISABLED", "").strip().lower() == "true"
        or os.getenv("OTEL_TRACES_EXPORTER", "").strip().lower() == "none"
    )


def configure_telemetry(service_name: str = "agentbench") -> None:
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if (
        telemetry_disabled()
        or not endpoint
        or isinstance(trace.get_tracer_provider(), TracerProvider)
    ):
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
    tracer = trace.get_tracer("agentbench")
    with tracer.start_as_current_span(name, attributes=attributes or {}) as current:
        yield current
