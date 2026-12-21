"""Настройка VictoriaMetrics"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/victoriametrics"
    assert (base / "docker-compose.yml").exists()
    assert (base / "vm.yml").exists()
    print("✓ Конфигурация VictoriaMetrics на месте")
    print()
    print("UI: http://localhost:8428/vmui")
    print("Remote write: http://localhost:8428/api/v1/write")
    print("Retention: 12 месяцев")


if __name__ == "__main__":
    check()
