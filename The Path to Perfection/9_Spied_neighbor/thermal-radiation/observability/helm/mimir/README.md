markdown
# Mimir Helm chart

## Установка
```bash
helm repo add grafana https://grafana.github.io/helm-charts
helm repo update
helm install mimir grafana/mimir-distributed \
    --namespace mimir --create-namespace \
    -f observability/helm/mimir/values.yaml
```

Компоненты

· Mimir (microservices).
· MinIO (dev).

Remote write

```
http://mimir-distributor.mimir.svc.cluster.local:8080/api/v1/push
```

UI

```bash
kubectl port-forward -n mimir svc/mimir-query-frontend 9009:8080
# http://localhost:9009
```

Ограничения

· MinIO — только для dev.
· Production — S3/GCS/Azure.
· Требует Helm 3+.
