#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    print("✓ Конфигурация Grafana Alerting на месте")
    print()
    print("Контактные точки: Slack, PagerDuty, Telegram")
    print("Правила: API Down, High Error Rate")
    print("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
