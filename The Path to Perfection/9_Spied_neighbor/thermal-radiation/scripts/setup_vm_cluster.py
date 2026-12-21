#!/usr/bin/env python
"""Настройка VictoriaMetrics Cluster."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/vm-cluster"
    assert (base / "docker-compose.yml").exists()
    assert (base / "vmstorage.yml").exists()
    print("✓ Конфигурация VictoriaMetrics Cluster на месте")
    print()
    print("Remote write: http://vminsert:8480/insert/0/prometheus/")
    print("Query: http://vmselect:8481/select/0/prometheus/vmui")


if __name__ == "__main__":
    check()
