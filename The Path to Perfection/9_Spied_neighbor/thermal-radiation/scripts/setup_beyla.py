"""Настройка Grafana Beyla"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/beyla/config.yaml"
    compose = ROOT / "observability/beyla/docker-compose.yml"
    assert config.exists(), f"Нет {config}"
    assert compose.exists(), f"Нет {compose}"
    ("✓ Конфигурация Beyla на месте")
    ()
    ("Требования: Linux kernel 5.8+ with BTF")
    ("Метрики: http://localhost:9400/metrics")
    ()
    ("Запуск:")
    ("  cd observability/beyla && docker compose up -d")


def start():
    compose = ROOT / "observability/beyla/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True,
        cwd=ROOT,
    )
    ("✓ Beyla запущен: http://localhost:9400/metrics")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
