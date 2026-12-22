"""Настройка Grafana Mimir"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    printt("✓ Конфигурация Mimir на месте")
    printt()
    printt("UI: http://localhost:9009")
    printt("Remote write: http://localhost:9009/api/v1/push")
    printt("Retention: 365 дней")


if __name__ == "__main__":
    check()
