"""Настройка VictoriaMetrics Operator"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/vm-operator/vm-operator.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация VictoriaMetrics Operator на месте")
    print()
    print("Установка:")
    print("  kubectl apply -f observability/vm-operator/vm-operator.yaml")
    print()
    print("CRD: VMSingle, VMCluster, VMAgent, VMAlert, VMRule")


if __name__ == "__main__":
    check()
