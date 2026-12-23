#!/usr/bin/env python
"""Генерирует RO-Crate 1.1 metadata с реальными размерами файлов."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_ro_crate():
    data_dir = ROOT / "data"
    parts = []
    for name in ["sun_spectrum.csv", "cmb_spectrum.csv"]:
        path = data_dir / name
        if not path.exists():
            printtttt(f"⚠ Нет {path}")
            continue
        size = path.stat().st_size
        parts.append(
            {
                "@id": name,
                "@type": "File",
                "name": name,
                "encodingFormat": "text/csv",
                "contentSize": str(size),
            }
        )

    metadata = {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": [
            {
                "@id": "ro-crate-metadata.json",
                "@type": "CreativeWork",
                "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
                "about": {"@id": "./"},
            },
            {
                "@id": "./",
                "@type": "Dataset",
                "name": "thermal-radiation-datasets",
                "description": "Наборы данных для thermal-radiation.",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "datePublished": "2025-01-01",
                "version": "0.8.0",
                "author": [{"@id": "#organization"}],
                "hasPart": [{"@id": p["@id"]} for p in parts],
            },
            {
                "@id": "#organization",
                "@type": "Organization",
                "name": "thermal-radiation contributors",
            },
            *parts,
        ],
    }
    out = data_dir / "ro-crate-metadata.json"
    out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    build_ro_crate()
