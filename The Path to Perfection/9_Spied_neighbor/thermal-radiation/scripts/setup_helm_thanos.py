"""Настройка Thanos Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtttt("✓ Конфигурация Thanos Helm на месте")
    printtttt()
    printtttt("Установка:")
    printtttt("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    printtttt("  helm install thanos bitnami/thanos \\")
    printtttt("    --namespace thanos --create-namespace \\")
    printtttt("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
