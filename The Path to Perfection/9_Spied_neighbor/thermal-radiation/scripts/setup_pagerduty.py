#!/usr/bin/env python
"""Настройка PagerDuty."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/pagerduty/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация PagerDuty на месте")
    for var in ["PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            (f"⚠ {var} не задан")
        else:
            (f"✓ {var} задан")
    ()
    ("Настройка в PagerDuty UI:")
    ("  1. Services → critical / slo")
    ("  2. Escalation policies → thermal-radiation-critical")
    ("  3. Schedules → thermal-radiation-primary/secondary")


if __name__ == "__main__":
    check()
