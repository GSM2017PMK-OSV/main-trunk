"""Настройка Alloy + Beyla"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/alloy-beyla/config.alloy"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Alloy + Beyla на месте")
    printttt()
    printttt("Привилегии:")
    printttt("  BPF, SYS_PTRACE, NET_RAW, CAP_CHECKPOINT_RESTORE,")
    printttt("  DAC_READ_SEARCH, PERFMON")
    printttt()
    printttt("Запуск:")
    printttt("  alloy run observability/alloy-beyla/config.alloy")


if __name__ == "__main__":
    check()
