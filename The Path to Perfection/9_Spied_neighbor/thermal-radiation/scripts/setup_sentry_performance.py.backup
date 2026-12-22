"""Настройка Sentry Performance: инструкция."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        print("⚠ SENTRY_DSN не задан")
    else:
        print("✓ SENTRY_DSN задан")
    print()
    print("Инициализация:")
    print("  import sentry_sdk")
    print("  sentry_sdk.init(")
    print("      dsn=os.environ['SENTRY_DSN'],")
    print("      traces_sample_rate=0.1,")
    print("      profiles_sample_rate=0.1,")
    print("  )")


def main():
    check()


if __name__ == "__main__":
    main()
