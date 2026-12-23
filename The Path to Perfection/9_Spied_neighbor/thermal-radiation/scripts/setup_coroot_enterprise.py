"""Настройка Coroot Enterprise"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/coroot-enterprise/docker-compose.yml"
    config = ROOT / "observability/coroot-enterprise/coroot.yaml"
    assert compose.exists(), f"Нет {compose}"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Coroot Enterprise на месте")
    for var in ["COROOT_LICENSE_KEY", "OPENAI_API_KEY"]:
        if not os.environ.get(var):
            (f"⚠ {var} не задан")
        else:
            (f"✓ {var} задан")
    ()
    ("Запуск:")
    ("  cd observability/coroot-enterprise && docker compose up -d")
    ("  UI: http://localhost:8080")


if __name__ == "__main__":
    check()
