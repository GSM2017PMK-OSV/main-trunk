# Grafana

## Дашборды
- `overview.json` — обзор (запросы, латентность, ошибки).
- `api.json` — REST API (по эндпоинтам, статусам).

## Запуск
```bash
python scripts/start_observability.py
# http://localhost:3000 (admin/admin)
Provisioning

· datasources.yml — Prometheus.
· dashboards/ — автоматическая загрузка.

Метрики для алертов

· rate(thermal_radiation_errors_total[5m]) > 0.1
· histogram_quantile(0.95, ...) > 1.0
· up{job="thermal-radiation-api"} == 0
