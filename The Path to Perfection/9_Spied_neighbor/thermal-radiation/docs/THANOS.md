# Thanos

## Что это
Long-term storage для Prometheus через S3.

## Компоненты
- Sidecar, Store, Query, Compactor.

## Retention
- Raw: 30 дней.
- 5m: 90 дней.
- 1h: 365 дней.

## UI
http://localhost:10912

## Ограничения
- Требует S3.
- Compactor — один инстанс.
