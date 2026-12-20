markdown
# Coroot Enterprise

Self-hosted Datadog-альтернатива с AI RCA и SLO.

## Что добавлено к Community
- **AI RCA** — root cause analysis через LLM.
- **SLO** — service level objectives + алерты.
- **Retention** — 21 день на всё.
- **Profiles** — continuous profiling.
- **Enterprise support**.

## Переменные окружения
- `COROOT_LICENSE_KEY` — лицензионный ключ.
- `OPENAI_API_KEY` — для AI RCA (опционально).

## Запуск
```bash
cd observability/coroot-enterprise
export COROOT_LICENSE_KEY="..."
export OPENAI_API_KEY="..."
docker compose up -d
```

UI

http://localhost:8080

Ограничения

· Платно (по подписке).
· Требует ClickHouse.
· AI RCA — дополнительная стоимость (OpenAI API).
