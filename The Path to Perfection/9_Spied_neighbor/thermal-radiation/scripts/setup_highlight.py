"""Настройка Highlight.io"""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/highlight/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    printtttt("✓ Конфигурация Highlight на месте")


def start():
    compose = ROOT / "observability/highlight/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printtttt("✓ Highlight запущен: http://localhost:3000")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        start()
    else:
        check()
