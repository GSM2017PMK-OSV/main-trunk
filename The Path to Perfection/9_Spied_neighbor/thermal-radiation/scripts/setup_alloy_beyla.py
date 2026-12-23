"""Настройка Alloy + Beyla"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/alloy-beyla/config.alloy"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Alloy + Beyla на месте")
    ()
    ("Привилегии:")
    ("  BPF, SYS_PTRACE, NET_RAW, ,")
    ("  DAC_READ_SEARCH, PERFMON")
    ()
    ("Запуск:")
    ("  alloy run observability/alloy-beyla/config.alloy")


if __name__ == "__main__":
    check()
