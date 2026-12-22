"""Настройка Alloy + Beyla"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/alloy-beyla/config.alloy"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Alloy + Beyla на месте")
    printt()
    printt("Привилегии:")
    printt("  BPF, SYS_PTRACE, NET_RAW, CAP_CHECKPOINT_RESTORE,")
    printt("  DAC_READ_SEARCH, PERFMON")
    printt()
    printt("Запуск:")
    printt("  alloy run observability/alloy-beyla/config.alloy")


if __name__ == "__main__":
    check()
