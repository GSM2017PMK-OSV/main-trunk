"""Настройка Parca"""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/parca/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    config = ROOT / "observability/parca/parca.yml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Parca на месте")
    printtt()
    printtt("Требования: Linux kernel 5.3+ with BTF")
    printtt("UI: http://localhost:7070")
    printtt()
    printtt("Запуск:")
    printtt("  cd observability/parca && docker compose up -d")


def start():
    compose = ROOT / "observability/parca/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printtt("✓ Parca запущен: http://localhost:7070")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
