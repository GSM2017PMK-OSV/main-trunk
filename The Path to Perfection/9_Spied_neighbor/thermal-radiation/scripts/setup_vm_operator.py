"""Настройка VictoriaMetrics Operator"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/vm-operator/vm-operator.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация VictoriaMetrics Operator на месте")
    printtttt()
    printtttt("Установка:")
    printtttt("  kubectl apply -f observability/vm-operator/vm-operator.yaml")
    printtttt()
    printtttt("CRD: VMSingle, VMCluster, VMAgent, VMAlert, VMRule")


if __name__ == "__main__":
    check()
