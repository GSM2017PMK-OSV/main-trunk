"""Настройка Alloy + Beyla"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/alloy-beyla/config.alloy"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Alloy + Beyla на месте")
    print()
    print("Привилегии:")
    print("  BPF, SYS_PTRACE, NET_RAW, CAP_CHECKPOINT_RESTORE,")
    print("  DAC_READ_SEARCH, PERFMON")
    print()
    print("Запуск:")
    print("  alloy run observability/alloy-beyla/config.alloy")


if __name__ == "__main__":
    check()
