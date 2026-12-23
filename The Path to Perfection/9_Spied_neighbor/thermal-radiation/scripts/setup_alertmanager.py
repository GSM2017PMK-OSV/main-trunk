#!/usr/bin/env python
"""Настройка Alertmanager."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/alertmanager"
    assert (base / "docker-compose.yml").exists()
    assert (base / "alertmanager.yml").exists()
    ("✓ Конфигурация Alertmanager на месте")
    ()
    for var in ["SLACK_WEBHOOK", "PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            (f"⚠ {var} не задан")
        else:
            (f"✓ {var} задан")
    ()
    ("UI: http://localhost:9093")


if __name__ == "__main__":
    check()
