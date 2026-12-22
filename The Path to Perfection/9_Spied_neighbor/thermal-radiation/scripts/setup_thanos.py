#!/usr/bin/env python
"""Настройка Thanos."""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos"
    assert (base / "docker-compose.yml").exists()
    assert (base / "thanos.yml").exists()
    printt("✓ Конфигурация Thanos на месте")
    printt()
    printt("Компоненты: sidecar, store, query, compactor")
    printt("UI: http://localhost:10912")
    printt("Prometheus: http://localhost:9090")
    printt("MinIO: http://localhost:9001 (thanos/thanos)")


def start():
    compose = ROOT / "observability/thanos/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printt("✓ Thanos запущен: http://localhost:10912")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
