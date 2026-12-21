markdown
# VictoriaMetrics Operator

Kubernetes-оператор для управления VictoriaMetrics.

## Установка
```bash
kubectl apply -f observability/vm-operator/vm-operator.yaml
```

CRD

· VMSingle — single-node.
· VMCluster — cluster.
· VMAgent — scraping.
· VMAlert — алерты.
· VMRule — правила.

Пример VMSingle

```yaml
apiVersion: operator.victoriametrics.com/v1beta1
kind: VMSingle
metadata:
  name: thermal-radiation
spec:
  retentionPeriod: "12"
  resources:
    requests:
      memory: 1Gi
```

Пример VMAgent

```yaml
apiVersion: operator.victoriametrics.com/v1beta1
kind: VMAgent
metadata:
  name: thermal-radiation
spec:
  remoteWrite:
    - url: http://vmsingle-thermal-radiation:8428/api/v1/write
  serviceScrapeSelector: {}
  podScrapeSelector: {}
```

Ограничения

· Требует Kubernetes.
· CRD — много.
· Для production — VMCluster.
