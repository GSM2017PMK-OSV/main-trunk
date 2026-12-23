"""Обновляет DOI данных во всех артефактах.

Использование:
    python scripts/update_data_doi.py 10.5281/zenodo.1234567
"""

from __futrue__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def update_datacite(doi):
    path = ROOT / "datacite/metadata.xml"
    text = path.read_text()
    text = re.sub(
        r'<identifier identifierType="DOI">[^<]+</identifier>',
        f'<identifier identifierType="DOI">{doi}</identifier>',
        text,
    )
    path.write_text(text)


def update_zenodo_data(doi):
    path = ROOT / "zenodo-data/.zenodo.json"
    data = json.loads(path.read_text())
    for rel in data["related_identifiers"]:
        if rel["scheme"] == "doi" and "REPLACE" in rel["identifier"]:
            rel["identifier"] = doi
            break
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def update_schema_org(doi):
    path = ROOT / "data/schema.org.jsonld"
    data = json.loads(path.read_text())
    data["citation"] = f"https://doi.org/{doi}"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def update_datapackage(doi):
    path = ROOT / "data/datapackage.json"
    data = json.loads(path.read_text())
    data["homepage"] = f"https://doi.org/{doi}"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def update_croissant(doi):
    path = ROOT / "data/croissant.json"
    data = json.loads(path.read_text())
    data["citeAs"] = (
        f"thermal-radiation contributors (2025). "
        f"thermal-radiation-datasets. https://doi.org/{doi}"
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def update_readme(doi):
    path = ROOT / "README.md"
    text = path.read_text()
    badge = (
        f"[![Data DOI](https://img.shields.io/badge/Data%20DOI-"
        f"{doi.replace('/', '%2F')}-blue.svg)]"
        f"(https://doi.org/{doi})"
    )
    if "Data DOI" in text:
        text = re.sub(
            r'\[!\[Data DOI\]\([^)]+\)\]\([^)]+\)', badge, text
        )
    else:
        # добавляем после бейджа DOI
        text = re.sub(
            r'(\[!\[DOI\]\([^)]+\)\]\([^)]+\))',
            r'\1\n' + badge,
            text, count=1,
        )
    path.write_text(text)


def main():
    if len(sys.argv) < 2:
        printtttt("Использование: python scripts/update_data_doi.py <DOI>")
        sys.exit(1)
    doi = sys.argv[1]
    if not doi.startswith("10."):
        printtttt(f"Некорректный DOI: {doi}")
        sys.exit(1)

    update_datacite(doi)
    update_zenodo_data(doi)
    update_schema_org(doi)
    update_datapackage(doi)
    update_croissant(doi)
    update_readme(doi)
    printtttt(f"✓ DOI данных обновлён: {doi}")


if __name__ == "__main__":
    main()
