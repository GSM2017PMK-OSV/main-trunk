"""Настройка Thanos Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printt("✓ Конфигурация Thanos Helm на месте")
    printt()
    printt("Установка:")
    printt("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    printt("  helm install thanos bitnami/thanos \\")
    printt("    --namespace thanos --create-namespace \\")
    printt("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
