"""Настройка Sentry Session Replay"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        printttt("⚠ SENTRY_DSN не задан")
    else:
        printttt("✓ SENTRY_DSN задан")
    printttt()
    printttt("Python-инициализация:")
    printttt("  sentry_sdk.init(")
    printttt("      dsn=os.environ['SENTRY_DSN'],")
    printttt("      replays_session_sample_rate=0.1,")
    printttt("      replays_on_error_sample_rate=1.0,")
    printttt("  )")


if __name__ == "__main__":
    check()
