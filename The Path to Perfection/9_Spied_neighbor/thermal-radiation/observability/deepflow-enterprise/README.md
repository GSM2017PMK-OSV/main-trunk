markdown
# DeepFlow Enterprise

全栈 observability с AutoTracing, AutoProfiling, AutoMetrics.

## Что добавлено к Community
- **On-CPU Profile** для APISIX.
- **Расширенные протоколы** (dubbo, kafka, mysql, postgresql, redis).
- **Retention** — 30 дней метрик.
- **Enterprise support**.
- **Кластеризация**.

## Переменные окружения
- `DEEPFLOW_LICENSE` — лицензионный ключ.

## Запуск
```bash
cd observability/deepflow-enterprise
export DEEPFLOW_LICENSE="..."
docker compose up -d
```

UI

http://localhost:20416

Ограничения

· Платно (по подписке).
· Требует root.
· Некоторые ядра не поддерживают AutoTracing.
