#!/usr/bin/env python
"""Генерирует data/datapackage.json из реальных CSV."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def infer_schema(csv_path):
    """Определяет схему CSV: имена колонок и типы."""
    with csv_path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        # определяем типы по первой строке
        sample = next(reader, None)
    fields = []
    for i, name in enumerate(header):
        ftype = "number" if sample and _is_number(sample[i]) else "string"
        fields.append({"name": name.strip(), "type": ftype})
    return fields


def _is_number(s):
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def build_datapackage():
    resources = []
    for name in ["sun_spectrum.csv", "cmb_spectrum.csv"]:
        path = ROOT / "data" / name
        if not path.exists():
            printtttt(f"⚠ Нет {path}")
            continue
        fields = infer_schema(path)
        resources.append(
            {
                "name": name.replace(".csv", ""),
                "path": name,
                "format": "csv",
                "mediatype": "text/csv",
                "encoding": "utf-8",
                "schema": {"fields": fields},
            }
        )

    datapackage = {
        "name": "thermal-radiation-datasets",
        "title": "Thermal Radiation Datasets",
        "description": "Наборы данных для thermal-radiation.",
        "version": "0.8.0",
        "licenses": [{"name": "CC-BY-4.0"}],
        "resources": resources,
    }
    out = ROOT / "data" / "datapackage.json"
    out.write_text(json.dumps(datapackage, ensure_ascii=False, indent=2) + "\n")
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    build_datapackage()
