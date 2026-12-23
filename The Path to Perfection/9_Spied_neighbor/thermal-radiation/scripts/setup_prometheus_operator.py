"""Настройка Prometheus Operator"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/prometheus-operator"
    assert (base / "prometheus.yaml").exists()
    assert (base / "servicemonitor.yaml").exists()
    assert (base / "prometheusrule.yaml").exists()
    ("✓ Конфигурация Prometheus Operator на месте")
    ()
    ("Применение:")
    ("  kubectl apply -f observability/prometheus-operator/prometheus.yaml")
    ("  kubectl apply -f observability/prometheus-operator/servicemonitor.yaml")
    ("  kubectl apply -f observability/prometheus-operator/prometheusrule.yaml")


if __name__ == "__main__":
    check()
