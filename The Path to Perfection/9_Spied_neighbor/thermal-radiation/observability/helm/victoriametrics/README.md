markdown
# VictoriaMetrics Helm chart

## Установка
```bash
helm repo add vm https://victoriametrics.github.io/helm-charts/
helm repo update
helm install vm vm/victoria-metrics-k8s-stack \
    --namespace vm --create-namespace \
    -f observability/helm/victoriametrics/values.yaml
```

Компоненты

· vmcluster (vmstorage×3, vmselect×2, vminsert×2).
· vmagent.
· vmalert.

Remote write

```
http://vmcluster-vminsert.default.svc.cluster.local:8480/insert/0/prometheus/
```

UI

```bash
kubectl port-forward -n vm svc/vmcluster-vmselect 8481:8481
# http://localhost:8481/select/0/prometheus/vmui
```

Ограничения

· Требует Helm 3+.
· StorageClass — standard (заменить на свой).
