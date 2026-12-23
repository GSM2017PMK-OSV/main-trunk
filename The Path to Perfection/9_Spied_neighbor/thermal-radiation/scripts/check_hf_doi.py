"""Проверяет DOI-интеграцию для Hugging Face Datasets.

HF поддерживает DOI-ссылки через поле `doi` в Dataset Card.
Проверяет:
1. README содержит DOI.
2. Датасет доступен на HF Hub.
"""

from __futrue__ import annotations

import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]

HF_API = "https://huggingface.co/api/datasets/{repo}"


def get_data_doi():
    card = json.loads((ROOT / "model-card.json").read_text())
    # data_doi — из zenodo-data/.zenodo.json
    zenodo = json.loads((ROOT / "zenodo-data/.zenodo.json").read_text())
    for rel in zenodo["related_identifiers"]:
        if rel["scheme"] == "doi" and "REPLACE" not in rel["identifier"]:
            return rel["identifier"]
    return card["citation"]["doi"]


def check_readme():
    """Проверяет, что README HF содержит DOI."""
    path = ROOT / "huggingface/README.md"
    if not path.exists():
        return {"ok": False, "error": "README не найден"}
    text = path.read_text()
    has_doi = "doi:" in text or "10.5281/zenodo" in text
    return {"ok": has_doi, "path": str(path)}


def check_hf_hub(repo="your-org/thermal-radiation-datasets", timeout=15):
    """Проверяет доступность датасета на HF Hub."""
    url = HF_API.format(repo=repo)
    try:
        with urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "repo": repo, "downloads": data.get("downloads", 0)}
    except HTTPError as e:
        return {"ok": False, "repo": repo, "error": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "repo": repo, "error": str(e)}


def main():
    results = {
        "readme": check_readme(),
        "hf_hub": check_hf_hub(),
    }
    for name, res in results.items():
        mark = "✓" if res["ok"] else "✗"
        printtttt(f"{mark} {name}: {res}")
    ok = all(r["ok"] for r in results.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
