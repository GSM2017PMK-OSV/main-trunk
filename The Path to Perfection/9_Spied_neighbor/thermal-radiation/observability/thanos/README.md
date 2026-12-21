# Thanos

Long-term storage для Prometheus через S3.

## Компоненты
- **Sidecar** — рядом с Prometheus, загружает блоки в S3.
- **Store** — читает блоки из S3.
- **Query** — единая точка запросов (PromQL).
- **Compactor** — сжатие и retention.

## Retention
- Raw (2h): 30 дней.
- 5m: 90 дней.
- 1h: 365 дней.

## UI
http://localhost:10912 (Query)

## Prometheus
http://localhost:9090

## MinIO Console
http://localhost:9001 (thanos/thanos)

## Ограничения
- Требует S3 (MinIO для dev).
- Compactor — один инстанс на bucket.
- Sidecar требует `--storage.tsdb.min-block-duration=2h`.
