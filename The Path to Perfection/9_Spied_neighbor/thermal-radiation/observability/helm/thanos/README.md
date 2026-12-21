markdown
# Thanos Helm chart

## Установка
```bash
helm repo add bitnami https://charts.bitnami.com/bitnami
helm repo update
helm install thanos bitnami/thanos \
    --namespace thanos --create-namespace \
    -f observability/helm/thanos/values.yaml
```

Компоненты

· Sidecar, Query, Store, Compactor, Query Frontend.
· MinIO (dev).

UI

```bash
kubectl port-forward -n thanos svc/thanos-query 10912:9090
# http://localhost:10912
```

Ограничения

· MinIO — только для dev.
· Production — S3/GCS/Azure.
· Требует Helm 3+.
