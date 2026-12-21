# Alertmanager

## Маршруты
- critical → PagerDuty + Slack.
- warning → Slack.
- info → Slack.
- SLO → PagerDuty.

## Ингибирование
- APIDown ингибирует HighErrorRate/HighLatency.

## UI
http://localhost:9093
