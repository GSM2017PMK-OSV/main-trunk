"""Настройка DeepFlow"""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/deepflow/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    printtt("✓ Конфигурация DeepFlow на месте")
    printtt()
    printtt("Требования: Linux kernel 4.14+")
    printtt("UI: http://localhost:20416")
    printtt()
    printtt("Запуск:")
    printtt("  cd observability/deepflow && docker compose up -d")


def start():
    compose = ROOT / "observability/deepflow/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printtt("✓ DeepFlow запущен: http://localhost:20416")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
