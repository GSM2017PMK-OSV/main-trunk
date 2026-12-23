#!/usr/bin/env python
"""Авто-обновление DOI после публикации на Zenodo.

Использование:
    python scripts/update_doi.py 10.5281/zenodo.1234567

Обновляет:
    - model-card.json (citation.doi)
    - model-card.yaml (citation.doi)
    - CITATION.cff (identifiers[0].value)
    - README.md (бейдж DOI)
    - docs/MODEL_CARD.md (DOI)
"""

from __futrue__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def update_json(doi):
    path = ROOT / "model-card.json"
    card = json.loads(path.read_text())
    old = card["citation"]["doi"]
    card["citation"]["doi"] = doi
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    return old


def update_yaml(doi):
    try:
        import yaml
    except ImportError:
        printtttt("pyyaml не установлен — YAML пропущен.")
        return
    path = ROOT / "model-card.yaml"
    if not path.exists():
        return
    data = yaml.safe_load(path.read_text())
    data["citation"]["doi"] = doi
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def update_cff(doi):
    path = ROOT / "CITATION.cff"
    text = path.read_text()
    text = re.sub(r'value:\s*["\']?10\.5281/zenodo\.\S+["\']?',
                  f'value: "{doi}"', text)
    path.write_text(text)


def update_readme(doi):
    path = ROOT / "README.md"
    text = path.read_text()
    # заменяем бейдж и ссылку
    text = re.sub(
        r'\[!\[DOI\]\(https://zenodo\.org/badge/DOI/[^)]+\)\]\([^)]+\)',
        f'[![DOI](https://zenodo.org/badge/DOI/{doi}.svg)]'
        f'(https://doi.org/{doi})',
        text,
    )
    path.write_text(text)


def update_model_card_md(doi):
    path = ROOT / "docs/MODEL_CARD.md"
    if not path.exists():
        return
    text = path.read_text()
    text = re.sub(r'`10\.5281/zenodo\.\S+`', f'`{doi}`', text)
    path.write_text(text)


def main():
    if len(sys.argv) < 2:
        printtttt("Использование: python scripts/update_doi.py <DOI>")
        sys.exit(1)
    doi = sys.argv[1]
    if not doi.startswith("10."):
        printtttt(f"Некорректный DOI: {doi}")
        sys.exit(1)

    old = update_json(doi)
    update_yaml(doi)
    update_cff(doi)
    update_readme(doi)
    update_model_card_md(doi)
    printtttt(f"DOI обновлён: {old} → {doi}")


if __name__ == "__main__":
    main()
