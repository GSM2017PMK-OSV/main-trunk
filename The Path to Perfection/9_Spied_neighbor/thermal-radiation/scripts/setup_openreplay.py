"""Настройка OpenReplay minimal stack"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/openreplay/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    env_example = ROOT / "observability/openreplay/common.env.example"
    assert env_example.exists(), f"Нет {env_example}"
    ("✓ Конфигурация OpenReplay на месте")
    ()
    ("Требования: 2 vCPU, 8 GB RAM, 50 GB storage (x86)")
    ("UI: http://localhost:9000")
    ()
    ("Запуск:")
    ("  cd observability/openreplay")
    ("  cp common.env.example common.env")
    ("  docker compose up -d")


def start():
    compose = ROOT / "observability/openreplay/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True,
        cwd=ROOT,
    )
    ("✓ OpenReplay запущен: http://localhost:9000")


def stop():
    compose = ROOT / "observability/openreplay/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "down"],
        check=True,
        cwd=ROOT,
    )
    ("✓ OpenReplay остановлен")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    elif len(sys.argv) > 1 and sys.argv[1] == "stop":
        stop()
    else:
        check()
