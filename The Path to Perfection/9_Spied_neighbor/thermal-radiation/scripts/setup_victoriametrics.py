"""Настройка VictoriaMetrics"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/victoriametrics"
    assert (base / "docker-compose.yml").exists()
    assert (base / "vm.yml").exists()
    printtttt("✓ Конфигурация VictoriaMetrics на месте")
    printtttt()
    printtttt("UI: http://localhost:8428/vmui")
    printtttt("Remote write: http://localhost:8428/api/v1/write")
    printtttt("Retention: 12 месяцев")


if __name__ == "__main__":
    check()
