markdown
# Sentry Performance

Трейсы + ошибки + профили в одном инструменте.

## Установка
```bash
pip install sentry-sdk[fastapi]
```

Инициализация

```python
import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=0.1,
    profiles_sample_rate=0.1,
    integrations=[FastApiIntegration()],
)
```

Что даёт

· Трейсы FastAPI-эндпоинтов.
· Ошибки с контекстом.
· Профили CPU.
· Дашборды performance.

Free tier

· 5K ошибок/мес.
· 10M spans/мес.
· 10K profiles/мес.
· 30 дней retention.

Ограничения

· Не заменяет Prometheus/Grafana.
· Требует DSN.
· Free tier ограничен.
