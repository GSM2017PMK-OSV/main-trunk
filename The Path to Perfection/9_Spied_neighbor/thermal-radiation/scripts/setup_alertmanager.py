#!/usr/bin/env python
"""Настройка Alertmanager."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/alertmanager"
    assert (base / "docker-compose.yml").exists()
    assert (base / "alertmanager.yml").exists()
    print("✓ Конфигурация Alertmanager на месте")
    print()
    for var in ["SLACK_WEBHOOK", "PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            print(f"⚠ {var} не задан")
        else:
            print(f"✓ {var} задан")
    print()
    print("UI: http://localhost:9093")


if __name__ == "__main__":
    check()
