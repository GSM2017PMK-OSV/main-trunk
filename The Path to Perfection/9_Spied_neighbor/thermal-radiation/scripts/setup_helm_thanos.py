"""Настройка Thanos Helm chart"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()
    ("✓ Конфигурация Thanos Helm на месте")
    ()
    ("Установка:")
    ("  helm repo add bitnami https://charts.bitnami.com/bitnami")
    ("  helm install thanos bitnami/thanos \\")
    ("    --namespace thanos --create-namespace \\")
    ("    -f observability/helm/thanos/values.yaml")


if __name__ == "__main__":
    check()
