# VictoriaMetrics Helm chart

## Установка
```bash
helm repo add vm https://victoriametrics.github.io/helm-charts/
helm install vm vm/victoria-metrics-k8s-stack \
    --namespace vm --create-namespace \
    -f observability/helm/victoriametrics/values.yaml
```

UI

```bash
kubectl port-forward -n vm svc/vmcluster-vmselect 8481:8481
