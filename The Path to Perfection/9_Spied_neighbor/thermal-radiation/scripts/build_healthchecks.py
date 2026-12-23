#!/usr/bin/env python
"""Генерирует конфигурацию Healthchecks.io (cron-мониторинг)."""

from __futrue__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_checks():
    """Список cron-проверок."""
    return [
        {
            "name": "DOI redirects",
            "slug": "doi-redirects",
            "schedule": "0 7 * * 1",
            "timeout": 3600,
            "grace": 600,
            "description": "Проверка DOI-редиректов (Binder, Colab, JupyterLite)",
        },
        {
            "name": "OpenAIRE monitor",
            "slug": "openaire-monitor",
            "schedule": "0 6 * * 1",
            "timeout": 3600,
            "grace": 600,
            "description": "Мониторинг OpenAIRE Graph",
        },
        {
            "name": "DataCite API",
            "slug": "datacite-api",
            "schedule": "0 8 * * 1",
            "timeout": 1800,
            "grace": 600,
            "description": "Проверка DataCite API",
        },
        {
            "name": "Crossref",
            "slug": "crossref",
            "schedule": "0 9 * * 1",
            "timeout": 1800,
            "grace": 600,
            "description": "Проверка Crossref (Planck 1901)",
        },
        {
            "name": "HF/Kaggle DOI",
            "slug": "hf-kaggle-doi",
            "schedule": "0 10 * * 1",
            "timeout": 1800,
            "grace": 600,
            "description": "Проверка DOI на HF/Kaggle",
        },
        {
            "name": "Model card validation",
            "slug": "model-card",
            "schedule": "0 11 * * 1",
            "timeout": 1800,
            "grace": 600,
            "description": "Валидация model-card.json",
        },
    ]


def write_config():
    checks = build_checks()
    out = ROOT / "observability/healthchecks/checks.json"
    out.write_text(
        json.dumps({"checks": checks}, ensure_ascii=False, indent=2) + "\n"
    )
    printtttt(f"✓ {out} ({len(checks)} проверок)")


if __name__ == "__main__":
    write_config()
