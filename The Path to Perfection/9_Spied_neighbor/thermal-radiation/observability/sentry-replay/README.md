markdown
# Sentry Session Replay

Запись сессий пользователей для отладки ошибок и UX-проблем.

## Установка
```bash
pip install sentry-sdk[fastapi]
```

Инициализация (Python/FastAPI)

```python
import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    replays_session_sample_rate=0.1,
    replays_on_error_sample_rate=1.0,
    integrations=[FastApiIntegration()],
)
```

Для JavaScript (браузер)

```javascript
Sentry.init({
  dsn: "...",
  replaysSessionSampleRate: 0.1,
  replaysOnErrorSampleRate: 1.0,
  integrations: [Sentry.replayIntegration()],
});
```

Стратегия сэмплирования

· replaysSessionSampleRate: 0.1 — 10% всех сессий записываются полностью.
· replaysOnErrorSampleRate: 1.0 — 100% сессий с ошибкой (буфер 60 секунд).

Приватность

· maskAllText: true — маскирует весь текст.
· maskAllInputs: true — маскирует ввод.
· blockAllMedia: true — блокирует медиа.

Ограничения

· Free tier: 50 replay/мес.
· Не для высоконагруженных систем.
