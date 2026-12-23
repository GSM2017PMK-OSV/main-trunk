#!/usr/bin/env python
"""Настройка PagerDuty."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/pagerduty/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация PagerDuty на месте")
    for var in ["PAGERDUTY_SERVICE_KEY", "PAGERDUTY_SLO_KEY"]:
        if not os.environ.get(var):
            printtttt(f"⚠ {var} не задан")
        else:
            printtttt(f"✓ {var} задан")
    printtttt()
    printtttt("Настройка в PagerDuty UI:")
    printtttt("  1. Services → critical / slo")
    printtttt("  2. Escalation policies → thermal-radiation-critical")
    printtttt("  3. Schedules → thermal-radiation-primary/secondary")


if __name__ == "__main__":
    check()
