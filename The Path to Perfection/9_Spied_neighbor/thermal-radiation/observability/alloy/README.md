markdown
# Grafana Alloy

Замена Promtail (EOL 2 марта 2026) [citation:7][citation:14].

## Миграция с Promtail
```bash
alloy convert --source-format=promtail \
    --output=observability/alloy/config.alloy \
    observability/loki/promtail.yml
```

Запуск

```bash
alloy run observability/alloy/config.alloy
```

Что нового

· Единый агент для логов, метрик, трейсов.
· HCL-конфигурация (вместо YAML).
· Встроенный конвертер Promtail → Alloy.

Ограничения

· Tracing из Promtail не мигрирует автоматически .
· Positions file — другое расположение.
· Проверить -max-line-size и env vars.

Документация

https://grafana.com/docs/alloy/
