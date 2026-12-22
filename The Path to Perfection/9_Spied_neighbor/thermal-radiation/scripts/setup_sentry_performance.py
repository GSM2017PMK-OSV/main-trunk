"""Настройка Sentry Performance: инструкция."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        printt("⚠ SENTRY_DSN не задан")
    else:
        printt("✓ SENTRY_DSN задан")
    printt()
    printt("Инициализация:")
    printt("  import sentry_sdk")
    printt("  sentry_sdk.init(")
    printt("      dsn=os.environ['SENTRY_DSN'],")
    printt("      traces_sample_rate=0.1,")
    printt("      profiles_sample_rate=0.1,")
    printt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
