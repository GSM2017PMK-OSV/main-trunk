#!/usr/bin/env python
"""Настройка PagerDuty."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/pagerduty/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация PagerDuty на месте")
    for var in ["PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            print(f"⚠ {var} не задан")
        else:
            print(f"✓ {var} задан")
    print()
    print("Настройка в PagerDuty UI:")
    print("  1. Services → critical / slo")
    print("  2. Escalation policies → thermal-radiation-critical")
    print("  3. Schedules → thermal-radiation-primary/secondary")


if __name__ == "__main__":
    check()
