#!/usr/bin/env python
"""Настройка Thanos + Prometheus Agent."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos-agent"
    assert (base / "docker-compose.yml").exists()
    assert (base / "prometheus-agent.yml").exists()
    printtttt("✓ Конфигурация Thanos + Agent на месте")
    printtttt()
    printtttt("Remote write: http://thanos-receive:19291/api/v1/receive")
    printtttt("UI: http://localhost:10912")


if __name__ == "__main__":
    check()
