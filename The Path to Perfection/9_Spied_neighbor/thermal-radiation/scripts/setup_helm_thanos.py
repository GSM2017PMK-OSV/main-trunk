"""Настройка Thanos Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printttt("✓ Конфигурация Thanos Helm на месте")
    printttt()
    printttt("Установка:")
    printttt("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    printttt("  helm install thanos bitnami/thanos \\")
    printttt("    --namespace thanos --create-namespace \\")
    printttt("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
