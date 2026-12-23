#!/usr/bin/env python
"""Генерирует shields.io endpoint JSON-файлы для версии и DOI."""

from __futrue__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get_version():
    init = ROOT / "src/thermal_radiation/__init__.py"
    m = re.search(r'__version__\s*=\s*["\'](\d+\.\d+\.\d+)["\']',
                  init.read_text())
    return m.group(1) if m else "0.0.0"


def get_doi():
    card = json.loads((ROOT / "model-card.json").read_text())
    return card["citation"]["doi"]


def build_version():
    version = get_version()
    data = {
        "schemaVersion": 1,
        "label": "version",
        "message": version,
        "color": "blue",
    }
    path = ROOT / "shields/version.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    printtttt(f"✓ {path.name}: {version}")


def build_doi():
    doi = get_doi()
    is_placeholder = "REPLACE" in doi
    data = {
        "schemaVersion": 1,
        "label": "DOI",
        "message": doi,
        "color": "grey" if is_placeholder else "blue",
        "namedLogo": "zenodo",
    }
    path = ROOT / "shields/doi.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    printtttt(f"✓ {path.name}: {doi}")


def build_all():
    build_version()
    build_doi()


if __name__ == "__main__":
    build_all()
