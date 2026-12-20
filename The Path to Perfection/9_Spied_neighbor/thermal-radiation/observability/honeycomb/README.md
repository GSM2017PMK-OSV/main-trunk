# Honeycomb

Observability для распределённых систем с мощным query-языком.

## Переменные окружения
- `HONEYCOMB_API_KEY`
- `HONEYCOMB_DATASET` (опционально)

## Установка
```bash
pip install opentelemetry-exporter-otlp

Интеграция

```python
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
exporter = OTLPSpanExporter(
    endpoint="https://api.honeycomb.io:443",
    headers={
        "x-honeycomb-team": os.environ["HONEYCOMB_API_KEY"],
        "x-honeycomb-dataset": "thermal-radiation",
    },
)
```

Free tier

· 20 млн событий/мес.
· 60 дней retention.
· Хорошо для небольших проектов.

Ограничения

· Не для высоконагруженных систем (платно).
· Query-язык Honeycomb (не PromQL).
