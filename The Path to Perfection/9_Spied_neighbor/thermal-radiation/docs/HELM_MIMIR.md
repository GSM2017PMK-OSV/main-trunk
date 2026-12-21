# Mimir Helm chart

## Установка
```bash
helm repo add grafana https://grafana.github.io/helm-charts
helm install mimir grafana/mimir-distributed \
    --namespace mimir --create-namespace \
    -f observability/helm/mimir/values.yaml
