"""Настройка Thanos Receive"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos-receive"
    assert (base / "docker-compose.yml").exists()
    assert (base / "thanos-receive.yml").exists()
    printtttt("✓ Конфигурация Thanos Receive на месте")
    printtttt()
    printtttt("Remote write: http://thanos-receive-router:19291/api/v1/receive")
    printtttt("UI: http://localhost:10912")


if __name__ == "__main__":
    check()
