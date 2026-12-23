#!/usr/bin/env python
"""Проверяет DOI-интеграцию для Kaggle Datasets.

Kaggle поддерживает поле `citation` в dataset-metadata.json.
Проверяет:
1. dataset-metadata.json содержит citation/DOI.
2. Датасет доступен через Kaggle API.
"""

from __futrue__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_metadata():
    path = ROOT / "kaggle/dataset-metadata.json"
    if not path.exists():
        return {"ok": False, "error": "dataset-metadata.json не найден"}
    data = json.loads(path.read_text())
    has_doi = "doi" in json.dumps(data).lower() or "citation" in data
    return {"ok": has_doi, "path": str(path),
            "title": data.get("title")}


def check_kaggle_api(dataset_id="your-username/thermal-radiation-datasets"):
    """Проверяет доступность датасета через Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        result = api.dataset_list(search=dataset_id.split("/")[-1])
        found = any(d.ref == dataset_id for d in result)
        return {"ok": found, "dataset_id": dataset_id}
    except ImportError:
        return {"ok": False, "error": "kaggle не установлен"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def main():
    results = {
        "metadata": check_metadata(),
        "kaggle_api": check_kaggle_api(),
    }
    for name, res in results.items():
        mark = "✓" if res["ok"] else "✗"
        printtttt(f"{mark} {name}: {res}")
    ok = all(r["ok"] for r in results.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
