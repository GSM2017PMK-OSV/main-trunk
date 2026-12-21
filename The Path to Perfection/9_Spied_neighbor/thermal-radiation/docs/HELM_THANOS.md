# Thanos Helm chart

## Установка
```bash
helm repo add bitnami https://charts.bitnami.com/bitnami
helm install thanos bitnami/thanos \
    --namespace thanos --create-namespace \
    -f observability/helm/thanos/values.yaml
```

UI

```bash
kubectl port-forward -n thanos svc/thanos-query 10912:9090
