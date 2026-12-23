"""Настройка Coroot"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/coroot/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    ("✓ Конфигурация Coroot на месте")
    ()
    ("Требования: Linux kernel 5.1+")
    ("UI: http://localhost:8080")
    ()
    ("Запуск:")
    ("  cd observability/coroot && docker compose up -d")


def start():
    compose = ROOT / "observability/coroot/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True,
        cwd=ROOT,
    )
    ("✓ Coroot запущен: http://localhost:8080")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
