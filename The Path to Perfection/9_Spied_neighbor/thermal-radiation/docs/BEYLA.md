markdown
# Grafana Beyla

Vendor-agnostic eBPF auto-instrumentation [citation:7].

## Требования
- Linux kernel 5.8+ with BTF [citation:7]
- eBPF enabled
- Capabilities: BPF, NET_ADMIN, NET_RAW, PERFMON, SYS_PTRACE, CHECKPOINT_RESTORE [citation:13]

## Интеграция с Alloy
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



Ограничения

· Только Linux.
· Требует elevated permissions.
