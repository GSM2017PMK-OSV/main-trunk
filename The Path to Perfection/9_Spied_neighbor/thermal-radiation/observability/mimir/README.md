# Grafana Mimir

Масштабируемое long-term storage для Prometheus.

## Режимы
- **Monolithic** (`-target=all`) — для dev/small.
- **Microservices** — для production (distributor, ingester, querier, ...).

## UI
http://localhost:9009

## Remote write (Prometheus)
```yaml
remote_write:
  - url: http://mimir:9009/api/v1/push
  Retention

365 дней (настраивается в limits).

Ограничения

· Filesystem storage — для dev.
· Для production — S3/GCS/Azure.
· Monolithic не для high-traffic.
