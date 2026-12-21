markdown
# Thanos Receive

Приём remote_write от Prometheus Agent и других источников.

## Что это
Замена Prometheus Sidecar: remote_write → Thanos Receive → S3.

## Компоненты
- **Router** — маршрутизация по tenant.
- **Receive** — приём, запись в TSDB, загрузка в S3.
- **Query** — PromQL.
- **Compactor** — retention.

## Remote write (Prometheus)
```yaml
remote_write:
  - url: http://thanos-receive-router:19291/api/v1/receive
    headers:
      THANOS-TENANT: thermal-radiation
```

UI

http://localhost:10912

Retention

· Raw: 30 дней.
· 5m: 90 дней.
· 1h: 365 дней.

Ограничения

· Router + Receive — минимум 2 инстанса.
· Hashring — статический (в production — динамический).
· Требует S3.
