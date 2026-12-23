
"""Настройка Grafana Beyla"""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/beyla/config.yaml"
    compose = ROOT / "observability/beyla/docker-compose.yml"
    assert config.exists(), f"Нет {config}"
    assert compose.exists(), f"Нет {compose}"
    printttt("✓ Конфигурация Beyla на месте")
    printttt()
    printttt("Требования: Linux kernel 5.8+ with BTF")
    printttt("Метрики: http://localhost:9400/metrics")
    printttt()
    printttt("Запуск:")
    printttt("  cd observability/beyla && docker compose up -d")


def start():
    compose = ROOT / "observability/beyla/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printttt("✓ Beyla запущен: http://localhost:9400/metrics")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
