markdown
# Prometheus

## Метрики
`src/thermal_radiation/metrics.py` экспортирует:
- `thermal_radiation_requests_total` — счётчик запросов.
- `thermal_radiation_request_duration_seconds` — гистограмма латентности.
- `thermal_radiation_planck_calls_total` — вызовы Планка.
- `thermal_radiation_inverse_fits_total` — обратные задачи.
- `thermal_radiation_temperature_last_kelvin` — gauge температуры.
- `thermal_radiation_active_requests` — активные запросы.
- `thermal_radiation_errors_total` — ошибки.

## Запуск
```bash
python scripts/start_observability.py
```

Интеграция с FastAPI

```python
from thermal_radiation import metrics
from thermal_radiation.api import app

metrics.setup_middleware(app)
metrics.expose_app(app)
# /metrics доступен
```

Проверка

```bash
curl http://localhost:8000/metrics | grep thermal_radiation
