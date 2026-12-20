# Loki

## Что это
Loki — система агрегации логов от Grafana Labs (как Prometheus, но для логов).

## Файлы
- `observability/loki/loki.yml` — конфигурация.
- `observability/loki/promtail.yml` — агент сбора.
- `observability/loki/docker-compose.yml` — запуск.

## Запуск
```bash
cd observability/loki && docker compose up -d
```

Интеграция с приложением

```python
from thermal_radiation.logging_config import setup_logging

setup_logging(json_format=True)   # JSON-логи
```

Запросы в Grafana

```
{job="thermal-radiation"}
{job="thermal-radiation"} |= "error"
{job="thermal-radiation"} | json | level="ERROR"
```

Retention

7 дней (настраивается в loki.yml).

Ограничения

· Не для высоконагруженных систем.
· Filesystem storage — для dev.
· Для production — S3/GCS.
