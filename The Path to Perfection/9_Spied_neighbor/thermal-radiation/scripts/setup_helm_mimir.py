"""Настройка Mimir Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printtttt("✓ Конфигурация Mimir Helm на месте")
    printtttt()
    printtttt("Установка:")
    printtttt("  helm repo add grafana https://grafana.github.io/helm-charts")
    printtttt("  helm install mimir grafana/mimir-distributed \\")
    printtttt("    --namespace mimir --create-namespace \\")
    printtttt("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
