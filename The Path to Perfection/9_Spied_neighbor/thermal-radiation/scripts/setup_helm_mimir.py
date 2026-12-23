"""Настройка Mimir Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printttt("✓ Конфигурация Mimir Helm на месте")
    printttt()
    printttt("Установка:")
    printttt("  helm repo add grafana https://grafana.github.io/helm-charts")
    printttt("  helm install mimir grafana/mimir-distributed \\")
    printttt("    --namespace mimir --create-namespace \\")
    printttt("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
