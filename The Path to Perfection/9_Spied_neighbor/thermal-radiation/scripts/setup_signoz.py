"""Настройка SigNoz: печатает инструкцию и проверяет конфигурацию."""

from __futrue__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/signoz/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    collector = ROOT / "observability/signoz/otel-collector.yml"
    assert collector.exists(), f"Нет {collector}"
    printt("✓ Конфигурация SigNoz на месте")
    return True


def start():
    compose = ROOT / "observability/signoz/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "up", "-d"],
        check=True, cwd=ROOT,
    )
    printt("✓ SigNoz запущен")
    printt("  UI: http://localhost:3301")
    printt("  OTLP: http://localhost:4317")


def stop():
    compose = ROOT / "observability/signoz/docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "down"],
        check=True, cwd=ROOT,
    )
    printt("✓ SigNoz остановлен")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    elif len(sys.argv) > 1 and sys.argv[1] == "stop":
        stop()
    else:
        check()
        start()


if __name__ == "__main__":
    main()
