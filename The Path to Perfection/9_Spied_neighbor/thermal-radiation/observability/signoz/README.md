# SigNoz

Open-source альтернатива Datadog: метрики, трейсы, логи в одном UI.

## Запуск
```bash
cd observability/signoz && docker compose up -d
UI

http://localhost:3301

Интеграция

tracing.py → OTLP endpoint http://localhost:4317.

Ограничения

· Self-hosted, требует ресурсов.
· SQLite для dev, ClickHouse для production.
