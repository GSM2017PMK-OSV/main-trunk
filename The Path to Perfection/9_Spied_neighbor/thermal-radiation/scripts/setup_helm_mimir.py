"""Настройка Mimir Helm chart"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    printt("✓ Конфигурация Mimir Helm на месте")
    printt()
    printt("Установка:")
    printt("  helm repo add grafana https://grafana.github.io/helm-charts")
    printt("  helm install mimir grafana/mimir-distributed \\")
    printt("    --namespace mimir --create-namespace \\")
    printt("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
