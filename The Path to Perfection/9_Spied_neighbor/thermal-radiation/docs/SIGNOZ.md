markdown
# SigNoz

## Что это
Open-source observability-платформа (метрики, трейсы, логи).

## Запуск
```bash
python scripts/setup_signoz.py
# UI: http://localhost:3301
```

Интеграция

· OTLP: http://localhost:4317.
· tracing.py → endpoint="http://localhost:4317".

Преимущества

· Self-hosted (контроль данных).
· Open-source.
· Единый UI.

Ограничения

· Требует ресурсов.
· SQLite для dev, ClickHouse для production.
