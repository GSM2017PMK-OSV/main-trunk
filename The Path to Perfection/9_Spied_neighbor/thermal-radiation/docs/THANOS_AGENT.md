markdown
# Thanos + Prometheus Agent

## Схема
```

Prometheus Agent (WAL) ──> Thanos Receive ──> S3
│
▼
Thanos Query

```

## Remote write
http://thanos-receive:19291/api/v1/receive

## UI
http://localhost:10912
