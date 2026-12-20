# Pixie

Kubernetes-native observability [citation:8].

## Требования
- Kubernetes cluster
- Privileged pods [citation:2]

## Деплой
```bash
cd observability/pixie && bash deploy.sh
```

Использование

```bash
px live px/http_data
px live px/service_stats
```

Ограничения

· Только Kubernetes.
· In-cluster storage.
