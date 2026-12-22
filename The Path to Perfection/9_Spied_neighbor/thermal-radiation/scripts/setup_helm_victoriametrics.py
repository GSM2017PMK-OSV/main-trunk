"""Настройка VictoriaMetrics Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtt("✓ Конфигурация VictoriaMetrics Helm на месте")
    printtt()
    printtt("Установка:")
    printtt("  helm repo add vm https://victoriametrics.github.io/helm-charts/")
    printtt("  helm install vm vm/victoria-metrics-k8s-stack \\")
    printtt("    --namespace vm --create-namespace \\")
    printtt("    -f observability/helm/victoriametrics/values.yaml")


if __name__ == "__main__":
    check()
