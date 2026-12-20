# Coroot

Self-hosted Datadog-альтернатива [citation:15].

## Требования
- Linux kernel 5.1+ [citation:3]
- ClickHouse (или Prometheus)

## Запуск
```bash
cd observability/coroot && docker compose up -d
```

UI

http://localhost:8080

Ограничения

· Требует ClickHouse.
· Privileged node-agent.
