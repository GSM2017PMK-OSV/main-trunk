"""Настройка Thanos Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtt("✓ Конфигурация Thanos Helm на месте")
    printtt()
    printtt("Установка:")
    printtt("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    printtt("  helm install thanos bitnami/thanos \\")
    printtt("    --namespace thanos --create-namespace \\")
    printtt("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
