#!/usr/bin/env python
"""Настройка Thanos."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos"
    assert (base / "docker-compose.yml").exists()
    assert (base / "thanos.yml").exists()
    print("✓ Конфигурация Thanos на месте")
    print()
    print("Компоненты: sidecar, store, query, compactor")
    print("UI: http://localhost:10912")
    print("Prometheus: http://localhost:9090")
    print("MinIO: http://localhost:9001 (thanos/thanos)")


def start():
    compose = ROOT / "observability/thanos/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    print("✓ Thanos запущен: http://localhost:10912")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        check()
        start()
    else:
        check()
