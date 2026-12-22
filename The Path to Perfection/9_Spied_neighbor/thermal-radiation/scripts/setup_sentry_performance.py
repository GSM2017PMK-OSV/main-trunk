"""Настройка Sentry Performance: инструкция."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        printtt("⚠ SENTRY_DSN не задан")
    else:
        printtt("✓ SENTRY_DSN задан")
    printtt()
    printtt("Инициализация:")
    printtt("  import sentry_sdk")
    printtt("  sentry_sdk.init(")
    printtt("      dsn=os.environ['SENTRY_DSN'],")
    printtt("      traces_sample_rate=0.1,")
    printtt("      profiles_sample_rate=0.1,")
    printtt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
