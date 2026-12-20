markdown
# Sentry Performance

## Что это
Трейсы + ошибки + профили в одном инструменте.

## Установка
```bash
pip install sentry-sdk[fastapi]
```

Инициализация

```python
import sentry_sdk
sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=0.1,
    profiles_sample_rate=0.1,
)
```

Бесплатный тариф

· 5K ошибок/мес.
· 10M spans/мес.
· 10K profiles/мес.
· 30 дней retention.
