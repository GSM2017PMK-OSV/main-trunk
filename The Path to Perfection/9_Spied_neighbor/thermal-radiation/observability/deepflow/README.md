markdown
# DeepFlow

全栈 observability: AutoTracing, AutoProfiling, AutoMetrics через eBPF [citation:4].

## Требования
- Linux kernel **4.14+** (для eBPF AutoTracing) [citation:10]
- Root (для kprobe/uprobe) [citation:4]
- `/proc/sys/kernel/kptr_restrict != 2` (для Continuous Profiler) [citation:4]

## Запуск
```bash
cd observability/deepflow && docker compose up -d
```

UI

http://localhost:20416

Что даёт

· AutoTracing (RPC-level, без кода) 
· AutoProfiling (On-CPU Profile) 
· AutoMetrics (RED metrics) 
· Network monitoring.

Kubernetes

```bash
kubectl apply -f https://raw.githubusercontent.com/deepflowio/deepflow/main/server/deploy/k8s/deepflow.yaml
```

Ограничения

· Требует root.
· kptr_restrict != 2.
· Некоторые ядра (KylinOS V10 SP2) не поддерживают AutoTracing .
