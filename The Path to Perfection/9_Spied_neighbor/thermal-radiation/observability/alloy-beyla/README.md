markdown
# Grafana Alloy + Beyla

Единый агент: eBPF + логи + метрики + трейсы.

## Что внутри
- `beyla.ebpf` — eBPF-инструментация HTTP/gRPC/SQL.
- `loki.source.file` + `loki.process` — логи.
- `prometheus.scrape` + `prometheus.remote_write` — метрики.
- `otelcol.exporter.otlp` — трейсы в Collector.

## Привилегии
Alloy требует capabilities: `BPF`, `SYS_PTRACE`, `NET_RAW`,
`CAP_CHECKPOINT_RESTORE`, `DAC_READ_SEARCH`, `PERFMON`.

## Запуск
```bash
alloy run observability/alloy-beyla/config.alloy
```

Преимущества

· Один агент вместо трёх (Promtail + Agent + Beyla).
· HCL-конфигурация.
· Авто-инструментация без кода.
