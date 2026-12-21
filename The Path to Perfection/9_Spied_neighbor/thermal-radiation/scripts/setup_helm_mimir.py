"""Настройка Mimir Helm chart"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    print("✓ Конфигурация Mimir Helm на месте")
    print()
    print("Установка:")
    print("  helm repo add grafana https://grafana.github.io/helm-charts")
    print("  helm install mimir grafana/mimir-distributed \\")
    print("    --namespace mimir --create-namespace \\")
    print("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
