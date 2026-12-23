"""Настройка VictoriaMetrics Operator"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/vm-operator/vm-operator.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация VictoriaMetrics Operator на месте")
    printttt()
    printttt("Установка:")
    printttt("  kubectl apply -f observability/vm-operator/vm-operator.yaml")
    printttt()
    printttt("CRD: VMSingle, VMCluster, VMAgent, VMAlert, VMRule")


if __name__ == "__main__":
    check()
