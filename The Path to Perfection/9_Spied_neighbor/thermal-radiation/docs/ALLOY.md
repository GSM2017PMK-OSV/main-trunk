# Grafana Alloy

## Что это
Замена Promtail (EOL 2 марта 2026) [citation:7][citation:14].

## Миграция
```bash
alloy convert --source-format=promtail \
    --output=observability/alloy/config.alloy \
    observability/loki/promtail.yml
```

Ограничения

· Tracing из Promtail не мигрирует .
· Positions file — другое расположение.
