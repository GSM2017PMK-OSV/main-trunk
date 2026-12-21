# Thanos Ruler

Алерты для Thanos: правила PromQL → Alertmanager.

## Компоненты
- Thanos Ruler — оценка правил.
- Thanos Query — PromQL.
- Alertmanager — маршрутизация.

## Правила
`rules/thermal-radiation.yaml`:
- APIDown (critical).
- HighErrorRate (warning).
- HighLatency (warning).
- InverseFitsFailing (warning).
- DOINotIndexed (info).
- ModelCardDrift (warning).
- APISLOBreach (critical).
- LatencySLOBreach (warning).

## UI
http://localhost:10912

## Alertmanager
http://localhost:9093

## Ограничения
- Требует S3.
- Правила — в отдельных файлах.
- Alertmanager — отдельный сервис.
