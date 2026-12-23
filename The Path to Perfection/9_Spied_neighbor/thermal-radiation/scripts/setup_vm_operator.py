"""Настройка VictoriaMetrics Operator"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/vm-operator/vm-operator.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация VictoriaMetrics Operator на месте")
    ()
    ("Установка:")
    ("  kubectl apply -f observability/vm-operator/vm-operator.yaml")
    ()
    ("CRD: VMSingle, VMCluster, VMAgent, VMAlert, VMRule")


if __name__ == "__main__":
    check()
