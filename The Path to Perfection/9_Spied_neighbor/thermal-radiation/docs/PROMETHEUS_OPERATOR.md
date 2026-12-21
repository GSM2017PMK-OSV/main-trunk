markdown
# Prometheus Operator

## CRD
Prometheus, ServiceMonitor, PrometheusRule.

## Установка
```bash
helm install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
    --namespace monitoring --create-namespace
```

Применение

```bash
kubectl apply -f observability/prometheus-operator/prometheus.yaml
kubectl apply -f observability/prometheus-operator/servicemonitor.yaml
kubectl apply -f observability/prometheus-operator/prometheusrule.yaml
