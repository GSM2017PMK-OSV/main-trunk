# Honeycomb

## Что это
Observability для распределённых систем (SaaS).

## Бесплатный тариф
- 20M событий/мес.
- 60 дней retention.

## Интеграция
```python
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
exporter = OTLPSpanExporter(
    endpoint="https://api.honeycomb.io:443",
    headers={
        "x-honeycomb-team": os.environ["HONEYCOMB_API_KEY"],
    },
)
