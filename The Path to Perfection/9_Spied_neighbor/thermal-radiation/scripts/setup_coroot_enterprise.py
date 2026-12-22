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
    printt("✓ Конфигурация Coroot Enterprise на месте")
    for var in ["COROOT_LICENSE_KEY", "OPENAI_API_KEY"]:
        if not os.environ.get(var):
            printt(f"⚠ {var} не задан")
        else:
            printt(f"✓ {var} задан")
    printt()
    printt("Запуск:")
    printt("  cd observability/coroot-enterprise && docker compose up -d")
    printt("  UI: http://localhost:8080")


if __name__ == "__main__":
    check()
