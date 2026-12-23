"""Настройка Sentry Session Replay"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/sentry-replay/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Sentry Replay на месте")
    if not os.environ.get("SENTRY_DSN"):
        ("⚠ SENTRY_DSN не задан")
    else:
        ("✓ SENTRY_DSN задан")
    ()
    ("Python-инициализация:")
    ("  sentry_sdk.init(")
    ("      dsn=os.environ['SENTRY_DSN'],")
    ("      replays_session_sample_rate=0.1,")
    ("      replays_on_error_sample_rate=1.0,")
    ("  )")


if __name__ == "__main__":
    check()
