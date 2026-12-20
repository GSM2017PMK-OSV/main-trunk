markdown
# Healthchecks.io

## Что это
Cron-мониторинг: сервис ждёт пинг от cron-задачи. Если пинга нет — алерт.

## Конфигурация
`observability/healthchecks/checks.json`

## Проверки
- DOI redirects (еженедельно).
- OpenAIRE monitor (еженедельно).
- DataCite API (еженедельно).
- Crossref (еженедельно).
- HF/Kaggle DOI (еженедельно).
- Model card validation (еженедельно).

## Интеграция с GitHub Actions
В workflow добавить:
```yaml
- name: Ping Healthchecks
  run: |
    curl -fsS -m 10 "https://hc-ping.com/<uuid>" || true
```

Free tier

· 20 checks.
· 3 месяца истории.
· Уведомления: email, Slack, Discord, webhook.
