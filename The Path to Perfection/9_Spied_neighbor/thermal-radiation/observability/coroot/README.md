markdown
# Coroot

Self-hosted Datadog-альтернатива: metrics, logs, traces, profiling, AI root cause [citation:15].

## Требования
- Linux kernel **5.1+** (4.2 supported) [citation:3]
- ClickHouse (или Prometheus)
- Privileged node-agent

## Запуск
```bash
cd observability/coroot && docker compose up -d
```

UI

http://localhost:8080

Что даёт

· Service map (автоматически).
· Metrics, logs, traces, profiles.
· SLO-based alerting.
· AI-powered root cause analysis.

Kubernetes

```bash
# Helm
helm install coroot coroot/coroot

# Operator
kubectl apply -f https://github.com/coroot/coroot-operator
```

Ограничения

· Требует ClickHouse для traces/logs/profiles.
· Privileged node-agent.
· Community Edition — без Enterprise-фич.
