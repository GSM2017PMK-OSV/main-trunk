#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    printtt("✓ Конфигурация Grafana Alerting на месте")
    printtt()
    printtt("Контактные точки: Slack, PagerDuty, Telegram")
    printtt("Правила: API Down, High Error Rate")
    printtt("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
