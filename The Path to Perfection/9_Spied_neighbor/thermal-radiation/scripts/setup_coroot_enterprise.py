"""Настройка Coroot Enterprise"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/coroot-enterprise/docker-compose.yml"
    config = ROOT / "observability/coroot-enterprise/coroot.yaml"
    assert compose.exists(), f"Нет {compose}"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Coroot Enterprise на месте")
    for var in ["COROOT_LICENSE_KEY", "OPENAI_API_KEY"]:
        if not os.environ.get(var):
            printtttt(f"⚠ {var} не задан")
        else:
            printtttt(f"✓ {var} задан")
    printtttt()
    printtttt("Запуск:")
    printtttt("  cd observability/coroot-enterprise && docker compose up -d")
    printtttt("  UI: http://localhost:8080")


if __name__ == "__main__":
    check()
