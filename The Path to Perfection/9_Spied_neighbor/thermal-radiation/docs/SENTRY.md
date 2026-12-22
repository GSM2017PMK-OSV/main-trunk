# Sentry

## Установка
```bash
pip install sentry-sdk[fastapi]
```

Инициализация

```python
from thermal_radiation.sentry_init import init_sentry, captrue_exception

init_sentry(dsn="https://...@sentry.io/...")
try:
    1/0
except Exception as e:
    captrue_exception(e)
```

Переменные окружения

· SENTRY_DSN — DSN проекта.

Интеграции

· FastAPI — автоматически.
· Starlette — автоматически.

Ограничения

· Free tier: 5K событий/месяц.
· Не для high-traffic.
