"""OpenTelemetry-инструментация для thermal-radiation.

Экспортирует трейсы в OTLP (Jaeger, Tempo, Datadog, Honeycomb).
Требует: pip install opentelemetry-api opentelemetry-sdk
         opentelemetry-exporter-otlp
         opentelemetry-instrumentation-fastapi
"""

from __future__ import annotations

import os

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    _HAS_OTEL = True
except ImportError:  # pragma: no cover
    trace = None
    TracerProvider = None
    BatchSpanProcessor = None
    Resource = None
    OTLPSpanExporter = None
    _HAS_OTEL = False

try:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    _HAS_FASTAPI_INSTR = True
except ImportError:  # pragma: no cover
    FastAPIInstrumentor = None
    _HAS_FASTAPI_INSTR = False


def _require_otel():
    if not _HAS_OTEL:
        raise ImportError(
            "Установите: pip install opentelemetry-api opentelemetry-sdk "
            "opentelemetry-exporter-otlp opentelemetry-instrumentation-fastapi"
        )


def setup_tracing(
    service_name="thermal-radiation",
    endpoint=None,
    environment="production",
):
    """Инициализирует OpenTelemetry-трейсинг.

    Parameters
    ----------
    service_name : str
    endpoint : str
        OTLP endpoint (gRPC), например "http://otel-collector:4317".
    environment : str
    """
    _require_otel()
    endpoint = endpoint or os.environ.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4317"
    )

    resource = Resource.create({
        "service.name": service_name,
        "deployment.environment": environment,
    })
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def instrument_fastapi(app):
    """Инструментирует FastAPI-приложение."""
    if not _HAS_FASTAPI_INSTR:
        raise ImportError(
            "Установите: pip install opentelemetry-instrumentation-fastapi"
        )
    FastAPIInstrumentor.instrument_app(app)
    return app


def get_tracer(name="thermal_radiation"):
    """Возвращает tracer для ручных спанов."""
    _require_otel()
    return trace.get_tracer(name)


def trace_planck(func):
    """Декоратор: оборачивает вызов Планка в спан."""
    if not _HAS_OTEL:
        return func
    tracer = trace.get_tracer("thermal_radiation")

    def wrapper(*args, **kwargs):
        with tracer.start_as_current_span("planck") as span:
            span.set_attribute("function", func.__name__)
            return func(*args, **kwargs)

    return wrapper


def trace_inverse(func):
    """Декоратор: оборачивает обратную задачу в спан."""
    if not _HAS_OTEL:
        return func
    tracer = trace.get_tracer("thermal_radiation")

    def wrapper(*args, **kwargs):
        with tracer.start_as_current_span("inverse") as span:
            span.set_attribute("function", func.__name__)
            try:
                result = func(*args, **kwargs)
                if isinstance(result, dict) and "T_fit" in result:
                    span.set_attribute("T_fit", result["T_fit"])
                return result
            except Exception as e:
                span.record_exception(e)
                raise

    return wrapper
