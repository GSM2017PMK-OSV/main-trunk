# Grafana Cloud

## Что это
Managed-observability: Prometheus, Loki, Tempo.

## Бесплатный тариф
- 50 GB metrics.
- 50 GB logs.
- 50 GB traces.
- 14 дней retention.

## Настройка
1. Создать аккаунт в [Grafana Cloud](https://grafana.com/products/cloud/).
2. Stack → Prometheus/Loki/Tempo → remote URLs.
3. Настроить `promtail.yml` и `prometheus.yml`.

## Преимущества
- Managed (не нужно обслуживать).
- Интеграция с Grafana.
