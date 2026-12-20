markdown
# OpenTelemetry

## Что это
Стандарт для трейсов, метрик и логов. Экспортирует в Jaeger, Tempo,
Datadog, Honeycomb, Grafana Cloud.

## Установка
```bash
pip install opentelemetry-api opentelemetry-sdk \
    opentelemetry-exporter-otlp \
    opentelemetry-instrumentation-fastapi
```

Интеграция в FastAPI

```python
from thermal_radiation import tracing

tracing.setup_tracing(
    service_name="thermal-radiation-api",
    endpoint="http://otel-collector:4317",
)
tracing.instrument_fastapi(app)
```

Ручные спаны

```python
from thermal_radiation.tracing import trace_planck

@trace_planck
def B_lambda(lam, T):
    ...
```

Collector

observability/otel/collector.yml — конфигурация.

Запуск

```bash
cd observability/jaeger && docker compose up -d
# Jaeger UI: http://localhost:16686
