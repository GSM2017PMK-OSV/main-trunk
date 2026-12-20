markdown
# PostHog

Product analytics + session replay + feature flags (open-source).

## Запуск (Docker Compose)
```bash
cd observability/posthog && docker compose up -d
```

UI

http://localhost:8000

Требования

· 4 vCPU, 16 GB RAM, 30+ GB storage.
· Ubuntu VM.

Важно

· Self-hosted официально не поддерживается (кроме hobby deployment).
· Security-фиксы выходят continuously (без тегов).
· ENCRYPTION_SALT_KEYS — raw 32-char string, не base64.

Интеграция (JS)

```javascript
posthog.init('your-api-key', {
  api_host: 'http://localhost:8000',
});
```

Ограничения

· Hobby deployment — не для production.
· Для production — PostHog Cloud (US/EU).
