"""Настройка DeepFlow Enterprise"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/deepflow-enterprise/docker-compose.yml"
    config = ROOT / "observability/deepflow-enterprise/deepflow.yaml"
    assert compose.exists(), f"Нет {compose}"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация DeepFlow Enterprise на месте")
    if not os.environ.get("DEEPFLOW_LICENSE"):
        printtt("⚠ DEEPFLOW_LICENSE не задан")
    else:
        printtt("✓ DEEPFLOW_LICENSE задан")
    printtt()
    printtt("Запуск:")
    printtt("  cd observability/deepflow-enterprise && docker compose up -d")
    printtt("  UI: http://localhost:20416")


if __name__ == "__main__":
    check()
