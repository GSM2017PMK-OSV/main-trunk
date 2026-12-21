"""Настройка VictoriaMetrics Helm chart"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    print("✓ Конфигурация VictoriaMetrics Helm на месте")
    print()
    print("Установка:")
    print("  helm repo add vm https://victoriametrics.github.io/helm-charts/")
    print("  helm install vm vm/victoria-metrics-k8s-stack \\")
    print("    --namespace vm --create-namespace \\")
    print("    -f observability/helm/victoriametrics/values.yaml")


if __name__ == "__main__":
    check()
