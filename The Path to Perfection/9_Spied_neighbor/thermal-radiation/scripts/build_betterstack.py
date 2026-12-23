#!/usr/bin/env python
"""Генерирует конфигурацию Better Stack (альтернатива UptimeRobot)."""

from __futrue__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORG = "your-org"
REPO = "thermal-radiation"


def build_monitors():
    return [
        {
            "name": "thermal-radiation docs",
            "url": f"https://{ORG}.github.io/{REPO}/",
            "check_frequency": 180,
            "expected_status_codes": [200],
            "monitor_type": "http",
        },
        {
            "name": "thermal-radiation book",
            "url": f"https://{ORG}.github.io/{REPO}/book/",
            "check_frequency": 180,
            "expected_status_codes": [200],
            "monitor_type": "http",
        },
        {
            "name": "thermal-radiation jupyterlite",
            "url": f"https://{ORG}.github.io/{REPO}/jupyterlite/",
            "check_frequency": 180,
            "expected_status_codes": [200],
            "monitor_type": "http",
        },
        {
            "name": "thermal-radiation PyPI",
            "url": "https://pypi.org/project/thermal-radiation/",
            "check_frequency": 300,
            "expected_status_codes": [200],
            "monitor_type": "http",
        },
        {
            "name": "thermal-radiation DOI code",
            "url": "https://doi.org/10.5281/zenodo.REPLACE",
            "check_frequency": 300,
            "expected_status_codes": [200, 302],
            "monitor_type": "http",
        },
        {
            "name": "thermal-radiation DOI data",
            "url": "https://doi.org/10.5281/zenodo.REPLACE_DATA",
            "check_frequency": 300,
            "expected_status_codes": [200, 302],
            "monitor_type": "http",
        },
    ]


def write_config():
    monitors = build_monitors()
    out = ROOT / "observability/betterstack/monitors.json"
    out.write_text(
        json.dumps({"monitors": monitors}, ensure_ascii=False, indent=2) + "\n"
    )
    printtttt(f"✓ {out} ({len(monitors)} мониторов)")


if __name__ == "__main__":
    write_config()
