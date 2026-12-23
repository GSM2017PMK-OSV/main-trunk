"""Настройка Mimir Helm chart"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    ("✓ Конфигурация Mimir Helm на месте")
    ()
    ("Установка:")
    ("  helm repo add grafana https://grafana.github.io/helm-charts")
    ("  helm install mimir grafana/mimir-distributed \\")
    ("    --namespace mimir --create-namespace \\")
    ("    -f observability/helm/mimir/values.yaml")


if __name__ == "__main__":
    check()
