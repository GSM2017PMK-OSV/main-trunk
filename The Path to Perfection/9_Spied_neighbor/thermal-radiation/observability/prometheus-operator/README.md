markdown
# Prometheus Operator

Kubernetes-оператор для управления Prometheus.

## CRD
- **Prometheus** — инстанс Prometheus.
- **ServiceMonitor** — scrape targets.
- **PrometheusRule** — алерты.
- **PodMonitor** — scrape pods.
- **Alertmanager** — Alertmanager.

## Установка
```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
    --namespace monitoring --create-namespace
```

Применение

```bash
kubectl apply -f observability/prometheus-operator/prometheus.yaml
kubectl apply -f observability/prometheus-operator/servicemonitor.yaml
kubectl apply -f observability/prometheus-operator/prometheusrule.yaml
```

UI

```bash
kubectl port-forward -n monitoring svc/prometheus-operated 9090
# http://localhost:9090
```

Ограничения

· Требует Kubernetes.
· Много CRD.
· Для production — kube-prometheus-stack.
