# Grafana Mimir

## Что это
Масштабируемое long-term storage для Prometheus.

## Режимы
- Monolithic (dev).
- Microservices (production).

## Remote write
http://localhost:9009/api/v1/push

## Ограничения
- Filesystem — dev.
- Production — S3/GCS.
