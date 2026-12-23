"""Настройка Prometheus Operator"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/prometheus-operator"
    assert (base / "prometheus.yaml").exists()
    assert (base / "servicemonitor.yaml").exists()
    assert (base / "prometheusrule.yaml").exists()
    printttt("✓ Конфигурация Prometheus Operator на месте")
    printttt()
    printttt("Применение:")
    printttt("  kubectl apply -f observability/prometheus-operator/prometheus.yaml")
    printttt("  kubectl apply -f observability/prometheus-operator/servicemonitor.yaml")
    printttt("  kubectl apply -f observability/prometheus-operator/prometheusrule.yaml")


if __name__ == "__main__":
    check()
