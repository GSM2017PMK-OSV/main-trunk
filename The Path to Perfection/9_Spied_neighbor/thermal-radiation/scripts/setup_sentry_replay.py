"""Настройка Sentry Session Replay"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        printtt("⚠ SENTRY_DSN не задан")
    else:
        printtt("✓ SENTRY_DSN задан")
    printtt()
    printtt("Python-инициализация:")
    printtt("  sentry_sdk.init(")
    printtt("      dsn=os.environ['SENTRY_DSN'],")
    printtt("      replays_session_sample_rate=0.1,")
    printtt("      replays_on_error_sample_rate=1.0,")
    printtt("  )")


if __name__ == "__main__":
    check()
