#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    printttt("✓ Конфигурация Grafana Alerting на месте")
    printttt()
    printttt("Контактные точки: Slack, PagerDuty, Telegram")
    printttt("Правила: API Down, High Error Rate")
    printttt("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
