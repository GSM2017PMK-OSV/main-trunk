markdown
# VictoriaMetrics

Быстрая альтернатива Prometheus (single-node и cluster).

## Single-node
```bash
cd observability/victoriametrics && docker compose up -d
```

UI

http://localhost:8428/vmui

Remote write

```yaml
remote_write:
  - url: http://victoriametrics:8428/api/v1/write
```

PromQL

Поддерживается полностью (совместимость с Prometheus).

Retention

12 месяцев (настраивается).

Преимущества

· Меньше RAM/CPU, чем Prometheus.
· Быстрее запросы.
· Single-node до 10M series.

Ограничения

· Не 100% PromQL-совместимость (некоторые функции).
· Cluster-версия — отдельные компоненты.
