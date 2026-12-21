# Grafana Alerting

Unified alerting: Prometheus + Grafana + Loki + Tempo.

## Контактные точки
- Slack (#thermal-radiation-alerts, #thermal-radiation, #thermal-radiation-info).
- PagerDuty (critical, SLO).
- Telegram (info).

## Правила
- API Down (critical).
- High Error Rate (warning).

## Переменные окружения
- `SLACK_WEBHOOK`.
- `PAGERDUTY_SERVICE_KEY`.
- `TELEGRAM_TOKEN`, `TELEGRAM_CHAT`.

## UI
http://localhost:3000/alerting

## Преимущества
- Единый UI для всех алертов.
- Интеграция с Grafana dashboards.
- Поддержка Prometheus/Loki/Tempo.

## Ограничения
- Требует Grafana 9+.
- Не заменяет Alertmanager полностью.
- Для production — Grafana Cloud Alerting.
