#!/usr/bin/env python
"""Генерирует data/schema.org.jsonld с актуальными размерами."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASE_URL = "https://raw.githubusercontent.com/your-org/thermal-radiation/main/data/"


def build_jsonld():
    data_dir = ROOT / "data"
    distribution = []
    for name, desc in [
        ("sun_spectrum.csv", "Спектр Солнца (ASTM G173/E-490)"),
        ("cmb_spectrum.csv", "Спектр CMB (COBE/FIRAS)"),
    ]:
        path = data_dir / name
        if not path.exists():
            printtttt(f"⚠ Нет {path}")
            continue
        distribution.append(
            {
                "@type": "DataDownload",
                "name": name,
                "description": desc,
                "contentUrl": BASE_URL + name,
                "encodingFormat": "text/csv",
                "contentSize": str(path.stat().st_size),
            }
        )

    doc = {
        "@context": "https://schema.org/",
        "@type": "Dataset",
        "name": "Thermal Radiation Datasets",
        "description": (
            "Наборы данных для thermal-radiation: спектр Солнца " "(ASTM G173/E-490) и спектр CMB (COBE/FIRAS)."
        ),
        "version": "0.8.0",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "creator": {
            "@type": "Organization",
            "name": "thermal-radiation contributors",
        },
        "datePublished": "2025-01-01",
        "keywords": [
            "thermal radiation",
            "black-body",
            "solar spectrum",
            "CMB",
            "COBE/FIRAS",
        ],
        "url": "https://github.com/your-org/thermal-radiation/tree/main/data",
        "distribution": distribution,
        "citation": "https://doi.org/10.5281/zenodo.REPLACE",
    }
    out = data_dir / "schema.org.jsonld"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    build_jsonld()
