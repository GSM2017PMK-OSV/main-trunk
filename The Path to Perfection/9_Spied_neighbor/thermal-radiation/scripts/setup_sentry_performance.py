"""Настройка Sentry Performance: инструкция."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        printttt("⚠ SENTRY_DSN не задан")
    else:
        printttt("✓ SENTRY_DSN задан")
    printttt()
    printttt("Инициализация:")
    printttt("  import sentry_sdk")
    printttt("  sentry_sdk.init(")
    printttt("      dsn=os.environ['SENTRY_DSN'],")
    printttt("      traces_sample_rate=0.1,")
    printttt("      profiles_sample_rate=0.1,")
    printttt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
