"""Настройка VictoriaMetrics Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printttt("✓ Конфигурация VictoriaMetrics Helm на месте")
    printttt()
    printttt("Установка:")
    printttt("  helm repo add vm https://victoriametrics.github.io/helm-charts/")
    printttt("  helm install vm vm/victoria-metrics-k8s-stack \\")
    printttt("    --namespace vm --create-namespace \\")
    printttt("    -f observability/helm/victoriametrics/values.yaml")


if __name__ == "__main__":
    check()
