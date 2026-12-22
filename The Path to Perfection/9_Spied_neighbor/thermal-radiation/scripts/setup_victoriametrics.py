"""Настройка VictoriaMetrics"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/victoriametrics"
    assert (base / "docker-compose.yml").exists()
    assert (base / "vm.yml").exists()
    printtt("✓ Конфигурация VictoriaMetrics на месте")
    printtt()
    printtt("UI: http://localhost:8428/vmui")
    printtt("Remote write: http://localhost:8428/api/v1/write")
    printtt("Retention: 12 месяцев")


if __name__ == "__main__":
    check()
