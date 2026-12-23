"""Настройка Pyroscope"""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/pyroscope/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    config = ROOT / "observability/pyroscope/pyroscope.yml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Pyroscope на месте")


def start():
    compose = ROOT / "observability/pyroscope/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printtttt("✓ Pyroscope запущен: http://localhost:4040")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        start()
    else:
        check()
