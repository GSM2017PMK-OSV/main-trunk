#!/usr/bin/env python
"""Генерирует DOI-совместимые ссылки для Binder, Colab, JupyterLite.

Формирует docs/DOI_LINKS.md с таблицей ссылок.
"""

from __futrue__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORG = "your-org"
REPO = "thermal-radiation"


def get_dois():
    card = json.loads((ROOT / "model-card.json").read_text())
    code_doi = card["citation"]["doi"]
    data_doi = "10.5281/zenodo.REPLACE_DATA"
    return code_doi, data_doi


def build_links():
    code_doi, data_doi = get_dois()

    links = {
        "code_doi": {
            "doi": code_doi,
            "url": f"https://doi.org/{code_doi}",
            "zenodo": f"https://zenodo.org/record/{code_doi.split('.')[-1]}",
        },
        "data_doi": {
            "doi": data_doi,
            "url": f"https://doi.org/{data_doi}",
            "zenodo": f"https://zenodo.org/record/{data_doi.split('.')[-1]}",
        },
        "binder": {
            "doi_url": f"https://doi.org/{code_doi}",
            "mybinder": (
                f"https://mybinder.org/v2/gh/{ORG}/{REPO}/main"
                "?urlpath=lab/tree/notebooks/01_thermal_radiation.ipynb"
            ),
            "badge": (
                f"[![Binder](https://mybinder.org/badge_logo.svg)]"
                f"(https://mybinder.org/v2/gh/{ORG}/{REPO}/main"
                "?urlpath=lab/tree/notebooks/01_thermal_radiation.ipynb)"
            ),
        },
        "colab": {
            "doi_url": f"https://doi.org/{code_doi}",
            "colab": (
                f"https://colab.research.google.com/github/{ORG}/{REPO}"
                "/blob/main/notebooks/01_thermal_radiation.ipynb"
            ),
            "badge": (
                f"[![Open In Colab](https://colab.research.google.com/assets/"
                f"colab-badge.svg)]"
                f"(https://colab.research.google.com/github/{ORG}/{REPO}"
                "/blob/main/notebooks/01_thermal_radiation.ipynb)"
            ),
        },
        "jupyterlite": {
            "doi_url": f"https://doi.org/{code_doi}",
            "url": f"https://{ORG}.github.io/{REPO}/jupyterlite/",
        },
    }

    return links


def write_md():
    links = build_links()
    lines = [
        "# DOI-ссылки и интеграции",
        "",
        "## DOI",
        "",
        f"- **Код:** [{links['code_doi']['doi']}]"
        f"({links['code_doi']['url']})",
        f"- **Данные:** [{links['data_doi']['doi']}]"
        f"({links['data_doi']['url']})",
        "",
        "## Binder",
        "",
        f"- DOI: [{links['binder']['doi_url']}]"
        f"({links['binder']['doi_url']})",
        f"- MyBinder: {links['binder']['mybinder']}",
        f"- Бейдж: {links['binder']['badge']}",
        "",
        "## Google Colab",
        "",
        f"- DOI: [{links['colab']['doi_url']}]"
        f"({links['colab']['doi_url']})",
        f"- Colab: {links['colab']['colab']}",
        f"- Бейдж: {links['colab']['badge']}",
        "",
        "## JupyterLite",
        "",
        f"- DOI: [{links['jupyterlite']['doi_url']}]"
        f"({links['jupyterlite']['doi_url']})",
        f"- URL: {links['jupyterlite']['url']}",
        "",
        "## Как это работает",
        "",
        "- DOI — постоянный идентификатор (Zenodo/DataCite).",
        "- Binder и Colab поддерживают DOI-ссылки через редирект.",
        "- JupyterLite — статический сайт, ссылка на GitHub Pages.",
    ]
    out = ROOT / "docs/DOI_LINKS.md"
    out.write_text("\n".join(lines) + "\n")
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    write_md()
