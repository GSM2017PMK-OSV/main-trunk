# Jaeger и Tempo

## Jaeger
- UI: http://localhost:16686
- OTLP gRPC: 4317
- OTLP HTTP: 4318

## Tempo
- HTTP: http://localhost:3200
- OTLP gRPC: 4317
- Интеграция с Grafana

## Запуск
```bash
cd observability/jaeger && docker compose up -d
```

Что внутри

· jaeger — all-in-one.
· tempo — Grafana Tempo.
· otel-collector — приём OTLP.

Переключение

В tracing.py укажите endpoint="http://otel-collector:4317".

Ограничения

· Jaeger all-in-one — для dev.
· Tempo — для production (нужен S3/GCS).
