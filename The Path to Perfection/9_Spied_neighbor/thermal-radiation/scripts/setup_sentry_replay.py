"""Настройка Sentry Session Replay"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        print("⚠ SENTRY_DSN не задан")
    else:
        print("✓ SENTRY_DSN задан")
    print()
    print("Python-инициализация:")
    print("  sentry_sdk.init(")
    print("      dsn=os.environ['SENTRY_DSN'],")
    print("      replays_session_sample_rate=0.1,")
    print("      replays_on_error_sample_rate=1.0,")
    print("  )")


if __name__ == "__main__":
    check()
