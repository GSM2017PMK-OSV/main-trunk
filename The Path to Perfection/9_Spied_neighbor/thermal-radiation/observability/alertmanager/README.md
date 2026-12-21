# Alertmanager

Маршрутизация алертов: Slack, PagerDuty, Telegram, Webhook.

## Маршруты
- **critical** → PagerDuty + Slack (#thermal-radiation-alerts).
- **warning** → Slack (#thermal-radiation).
- **info** → Slack (#thermal-radiation-info).
- **SLO** → PagerDuty + Slack (#thermal-radiation-slo).

## Ингибирование
- APIDown ингибирует HighErrorRate/HighLatency.
- Critical ингибирует Warning.

## Переменные окружения
- `SLACK_WEBHOOK` — Slack webhook.
- `PAGERDUTY_SERVICE_KEY` — PagerDuty (critical).
- `PAGERDUTY_SLO_KEY` — PagerDuty (SLO).

## UI
http://localhost:9093

## Ограничения
- Требует настроенные webhooks.
- PagerDuty — платно (free tier 5 users).
- Slack — каналы должны существовать.
