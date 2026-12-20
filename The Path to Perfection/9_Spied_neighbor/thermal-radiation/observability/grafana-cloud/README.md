# Grafana Cloud

Managed observability: Prometheus, Loki, Tempo, Grafana.

## Переменные окружения
- `GRAFANA_CLOUD_USER`
- `GRAFANA_CLOUD_API_KEY`

## Free tier
- 50 GB metrics/мес.
- 50 GB logs/мес.
- 50 GB traces/мес.
- 14 дней retention.

## Настройка
1. Создать аккаунт в [Grafana Cloud](https://grafana.com/products/cloud/).
2. Stack → Prometheus/Loki/Tempo → получить remote URLs.
3. Настроить `promtail.yml` и `prometheus.yml`.

## Преимущества
- Managed (не нужно обслуживать).
- Интеграция с Grafana.
- Free tier достаточен для small/medium.

## Ограничения
- Retention 14 дней (free).
- Платно для больших объёмов.
