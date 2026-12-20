# Sentry Session Replay

## Что это
Запись сессий пользователей (DOM-события, не видео) для отладки.

## Стратегия
- 10% сессий — полная запись.
- 100% сессий с ошибкой — буфер 60 секунд[citation:5][citation:11].

## Приватность
- `maskAllText: true` — маскирует текст.
- `maskAllInputs: true` — маскирует ввод.
- `blockAllMedia: true` — блокирует медиа[citation:5].

## Ограничения
- Free tier: 50 replay/мес.
- Не для high-traffic.
