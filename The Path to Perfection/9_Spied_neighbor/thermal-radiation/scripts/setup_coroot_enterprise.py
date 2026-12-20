"""Настройка Coroot Enterprise"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/coroot-enterprise/docker-compose.yml"
    config = ROOT / "observability/coroot-enterprise/coroot.yaml"
    assert compose.exists(), f"Нет {compose}"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Coroot Enterprise на месте")
    for var in ["COROOT_LICENSE_KEY", "OPENAI_API_KEY"]:
        if not os.environ.get(var):
            print(f"⚠ {var} не задан")
        else:
            print(f"✓ {var} задан")
    print()
    print("Запуск:")
    print("  cd observability/coroot-enterprise && docker compose up -d")
    print("  UI: http://localhost:8080")


if __name__ == "__main__":
    check()
