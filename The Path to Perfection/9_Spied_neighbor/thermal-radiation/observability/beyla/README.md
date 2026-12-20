markdown
# Grafana Beyla

Vendor-agnostic eBPF auto-instrumentation для HTTP/S и gRPC [citation:7].

## Требования
- Linux kernel **5.8+ with BTF** (или RHEL 4.18 build 348+) [citation:7]
- eBPF enabled
- Привилегии: `sudo` или capabilities [citation:7]

## Запуск (Docker Compose)
```bash
cd observability/beyla && docker compose up -d
```

Метрики

http://localhost:9400/metrics

Интеграция с Alloy

```hcl
beyla.ebpf "default" {
  open_port = "8000"
  traces {
    instrumentations = ["http", "grpc", "sql"]
    sampler {
      name = "traceidratio"
      arg  = "0.1"
    }
  }
}
```

Alloy требует capabilities: BPF, SYS_PTRACE, NET_RAW, CAP_CHECKPOINT_RESTORE, DAC_READ_SEARCH, PERFMON .

Kubernetes (unprivileged, recommended)

```yaml
securityContext:
  privileged: false
  capabilities:
    add: [BPF, NET_ADMIN, NET_RAW, PERFMON, SYS_PTRACE, CHECKPOINT_RESTORE]
```



Ограничения

· Только Linux.
· Требует elevated permissions.
· Не для Windows/macOS.
