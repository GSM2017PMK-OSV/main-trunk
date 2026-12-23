"""Настройка Sentry Performance: инструкция."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-performance/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Sentry Performance на месте")
    if not os.environ.get("SENTRY_DSN"):
        ("⚠ SENTRY_DSN не задан")
    else:
        ("✓ SENTRY_DSN задан")
    ()
    ("Инициализация:")
    ("  import sentry_sdk")
    ("  sentry_sdk.init(")
    ("      dsn=os.environ['SENTRY_DSN'],")
    ("      traces_sample_rate=0.1,")
    ("      profiles_sample_rate=0.1,")
    ("  )")


def main():
    check()


if __name__ == "__main__":
    main()
