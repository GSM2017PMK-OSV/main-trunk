# Mimir Helm chart

## Установка
```bash
helm repo add grafana https://grafana.github.io/helm-charts
helm install mimir grafana/mimir-distributed \
    --namespace mimir --create-namespace \
    -f observability/helm/mimir/values.yaml

UI

```bash
kubectl port-forward -n mimir svc/mimir-query-frontend 9009:8080
