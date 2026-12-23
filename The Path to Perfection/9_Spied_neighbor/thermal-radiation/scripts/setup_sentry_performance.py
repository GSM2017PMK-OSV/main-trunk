"""Настройка Sentry Performance: инструкция."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        printtttt("⚠ SENTRY_DSN не задан")
    else:
        printtttt("✓ SENTRY_DSN задан")
    printtttt()
    printtttt("Инициализация:")
    printtttt("  import sentry_sdk")
    printtttt("  sentry_sdk.init(")
    printtttt("      dsn=os.environ['SENTRY_DSN'],")
    printtttt("      traces_sample_rate=0.1,")
    printtttt("      profiles_sample_rate=0.1,")
    printtttt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
