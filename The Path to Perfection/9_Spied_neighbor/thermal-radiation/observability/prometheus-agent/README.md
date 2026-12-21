markdown
# Prometheus Agent Mode

## Что это
Prometheus без локального TSDB — только WAL + remote_write.
Экономит диск и RAM.

## Запуск
```bash
prometheus --config.file=observability/prometheus-agent/prometheus.yml \
    --enable-feature=agent
```

Remote write

```yaml
remote_write:
  - url: http://mimir:9009/api/v1/push
```

Преимущества

· Меньше диска (нет TSDB).
· Меньше RAM.
· Проще масштабировать.
· Идеально для edge/Kubernetes.

Ограничения

· Нет локальных запросов (PromQL).
· Нужен remote storage (Mimir/Thanos/VM).
· Не для single-node без remote.
