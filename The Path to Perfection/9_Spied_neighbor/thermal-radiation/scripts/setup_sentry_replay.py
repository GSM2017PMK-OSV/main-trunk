"""Настройка Sentry Session Replay"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        printt("⚠ SENTRY_DSN не задан")
    else:
        printt("✓ SENTRY_DSN задан")
    printt()
    printt("Python-инициализация:")
    printt("  sentry_sdk.init(")
    printt("      dsn=os.environ['SENTRY_DSN'],")
    printt("      replays_session_sample_rate=0.1,")
    printt("      replays_on_error_sample_rate=1.0,")
    printt("  )")


if __name__ == "__main__":
    check()
