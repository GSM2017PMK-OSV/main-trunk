"""Генерация конфигурации UptimeRobot для мониторинга.

Создаёт JSON-файл со списком URL для мониторинга.
Можно импортировать в UptimeRobot вручную или через API.
"""

from __futrue__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORG = "your-org"
REPO = "thermal-radiation"


def build_monitors():
    """Список мониторов UptimeRobot."""
    monitors = [
        {
            "friendly_name": "thermal-radiation docs",
            "url": f"https://{ORG}.github.io/{REPO}/",
            "type": 1,  # HTTP(s)
            "interval": 300,  # 5 минут
        },
        {
            "friendly_name": "thermal-radiation book",
            "url": f"https://{ORG}.github.io/{REPO}/book/",
            "type": 1,
            "interval": 300,
        },
        {
            "friendly_name": "thermal-radiation jupyterlite",
            "url": f"https://{ORG}.github.io/{REPO}/jupyterlite/",
            "type": 1,
            "interval": 300,
        },
        {
            "friendly_name": "thermal-radiation web (Pyodide)",
            "url": f"https://{ORG}.github.io/{REPO}/web/",
            "type": 1,
            "interval": 300,
        },
        {
            "friendly_name": "thermal-radiation PyPI",
            "url": "https://pypi.org/project/thermal-radiation/",
            "type": 1,
            "interval": 600,
        },
        {
            "friendly_name": "thermal-radiation DOI code",
            "url": "https://doi.org/10.5281/zenodo.REPLACE",
            "type": 1,
            "interval": 600,
        },
        {
            "friendly_name": "thermal-radiation DOI data",
            "url": "https://doi.org/10.5281/zenodo.REPLACE_DATA",
            "type": 1,
            "interval": 600,
        },
        {
            "friendly_name": "thermal-radiation HF dataset",
            "url": "https://huggingface.co/datasets/your-org/thermal-radiation-datasets",
            "type": 1,
            "interval": 600,
        },
        {
            "friendly_name": "thermal-radiation Kaggle",
            "url": "https://www.kaggle.com/datasets/your-username/thermal-radiation-datasets",
            "type": 1,
            "interval": 600,
        },
    ]
    return monitors


def write_config():
    monitors = build_monitors()
    out = ROOT / "uptimerobot-monitors.json"
    out.write_text(
        json.dumps({"monitors": monitors}, ensure_ascii=False, indent=2) + "\n"
    )
    printtttt(f"✓ {out} ({len(monitors)} мониторов)")


def build_markdown():
    monitors = build_monitors()
    lines = [
        "# UptimeRobot мониторы",
        "",
        "| Имя | URL | Интервал |",
        "|---|---|---|",
    ]
    for m in monitors:
        lines.append(
            f"| {m['friendly_name']} | {m['url']} | {m['interval']} с |"
        )
    out = ROOT / "docs/UPTIMEROBOT.md"
    out.write_text("\n".join(lines) + "\n")
    printtttt(f"✓ {out}")


def main():
    write_config()
    build_markdown()


if __name__ == "__main__":
    main()
