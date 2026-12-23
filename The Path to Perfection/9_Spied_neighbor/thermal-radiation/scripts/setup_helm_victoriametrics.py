"""Настройка VictoriaMetrics Helm chart"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    ("✓ Конфигурация VictoriaMetrics Helm на месте")
    ()
    ("Установка:")
    ("  helm repo add vm https://victoriametrics.github.io/helm-charts/")
    ("  helm install vm vm/victoria-metrics-k8s-stack \\")
    ("    --namespace vm --create-namespace \\")
    ("    -f observability/helm/victoriametrics/values.yaml")


if __name__ == "__main__":
    check()
