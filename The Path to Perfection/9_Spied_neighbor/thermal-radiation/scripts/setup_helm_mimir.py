"""Настройка Mimir Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtt("✓ Конфигурация Mimir Helm на месте")
    printtt()
    printtt("Установка:")
    printtt("  helm repo add grafana https://grafana.github.io/helm-charts")
    printtt("  helm install mimir grafana/mimir-distributed \\")
    printtt("    --namespace mimir --create-namespace \\")
    printtt("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
