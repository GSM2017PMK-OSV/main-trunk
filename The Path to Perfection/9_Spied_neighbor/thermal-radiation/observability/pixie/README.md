markdown
# Pixie

Kubernetes-native observability через eBPF. Авто-телеметрия, in-cluster edge compute, PxL-скрипты [citation:8].

## Требования
- Kubernetes cluster
- `vizier-pem-*` pods требуют **privileged access** [citation:2]
- Operator Lifecycle Manager (OLM) — опционально

## Деплой
```bash
cd observability/pixie
bash deploy.sh
```

Использование

```bash
# Список скриптов
px scripts list

# HTTP-трафик
px live px/http_data

# Сервисная карта
px live px/service_stats
```

Что даёт

· Full-body requests/responses.
· Service map.
· Continuous profiling.
· Database query profiling.
· Network monitoring (DNS, TCP drops).

Ограничения

· Только Kubernetes.
· Требует privileged pods.
· In-cluster storage (не для long-term retention).
