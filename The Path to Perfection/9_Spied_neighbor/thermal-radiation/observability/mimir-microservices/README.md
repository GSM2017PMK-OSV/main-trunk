markdown
# Grafana Mimir (microservices)

Production-режим: каждый компонент — отдельный сервис.

## Компоненты
- **Distributor** — приём remote_write.
- **Ingester** — запись в TSDB.
- **Querier** — PromQL.
- **Query Frontend** — кэш, split.
- **Store Gateway** — чтение из S3.
- **Compactor** — retention.
- **Ruler** — алерты.
- **Gateway** — nginx.

## Remote write
```yaml
remote_write:
  - url: http://gateway:9009/api/v1/push
    headers:
      X-Scope-OrgID: thermal-radiation
```

UI

http://localhost:9009

Retention

365 дней.

Ограничения

· Требует S3.
· Memberlist для кластера.
· Multi-tenant (X-Scope-OrgID).
