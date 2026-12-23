"""Настройка VictoriaMetrics Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtttt("✓ Конфигурация VictoriaMetrics Helm на месте")
    printtttt()
    printtttt("Установка:")
    printtttt("  helm repo add vm https://victoriametrics.github.io/helm-charts/")
    printtttt("  helm install vm vm/victoria-metrics-k8s-stack \\")
    printtttt("    --namespace vm --create-namespace \\")
    printtttt("    -f observability/helm/victoriametrics/values.yaml")


if __name__ == "__main__":
    check()
