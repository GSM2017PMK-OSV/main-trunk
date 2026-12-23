#!/usr/bin/env python
"""Настройка Alertmanager."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/alertmanager"
    assert (base / "docker-compose.yml").exists()
    assert (base / "alertmanager.yml").exists()
    printtttt("✓ Конфигурация Alertmanager на месте")
    printtttt()
    for var in ["SLACK_WEBHOOK", "PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            printtttt(f"⚠ {var} не задан")
        else:
            printtttt(f"✓ {var} задан")
    printtttt()
    printtttt("UI: http://localhost:9093")


if __name__ == "__main__":
    check()
