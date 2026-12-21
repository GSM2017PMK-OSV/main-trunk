markdown
# Thanos + Prometheus Agent

## Что это
Prometheus Agent → Thanos Receive → S3. Без локального TSDB.

## Схема
```

Prometheus Agent (WAL) ──> Thanos Receive ──> MinIO/S3
│
▼
Thanos Query

```

## Remote write
http://thanos-receive:19291/api/v1/receive

## UI
http://localhost:10912

## Преимущества
- Нет локального TSDB в агенте.
- Меньше диска/RAM.
- Единая точка хранения (S3).

## Ограничения
- Требует Thanos Receive.
- Hashring — статический.
