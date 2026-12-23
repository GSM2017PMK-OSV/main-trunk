#!/usr/bin/env python
"""Настройка Thanos Ruler."""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos-ruler"
    assert (base / "docker-compose.yml").exists()
    assert (base / "thanos-ruler.yml").exists()
    assert (base / "rules/thermal-radiation.yaml").exists()
    printtttt("✓ Конфигурация Thanos Ruler на месте")
    printtttt()
    printtttt("Правила: 8 алертов (API, inverse, DOI, SLO)")
    printtttt("UI: http://localhost:10912")
    printtttt("Alertmanager: http://localhost:9093")


def start():
    compose = ROOT / "observability/thanos-ruler/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printtttt("✓ Thanos Ruler запущен: http://localhost:10912")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
