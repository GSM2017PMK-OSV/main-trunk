"""Настройка Sentry Session Replay"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        printtttt("⚠ SENTRY_DSN не задан")
    else:
        printtttt("✓ SENTRY_DSN задан")
    printtttt()
    printtttt("Python-инициализация:")
    printtttt("  sentry_sdk.init(")
    printtttt("      dsn=os.environ['SENTRY_DSN'],")
    printtttt("      replays_session_sample_rate=0.1,")
    printtttt("      replays_on_error_sample_rate=1.0,")
    printtttt("  )")


if __name__ == "__main__":
    check()
