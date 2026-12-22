"""Настройка Thanos Helm chart"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    print("✓ Конфигурация Thanos Helm на месте")
    print()
    print("Установка:")
    print("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    print("  helm install thanos bitnami/thanos \\")
    print("    --namespace thanos --create-namespace \\")
    print("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
