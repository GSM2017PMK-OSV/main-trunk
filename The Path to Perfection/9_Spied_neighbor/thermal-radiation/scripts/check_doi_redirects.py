"""Проверяет DOI-редиректы для Binder, Colab, JupyterLite, HF, Kaggle.

Использование:
    python scripts/check_doi_redirects.py

Проверяет:
1. https://doi.org/<code_doi> → 302 на Zenodo.
2. https://doi.org/<data_doi> → 302 на Zenodo.
3. Binder-ссылка доступна.
4. Colab-ссылка доступна.
5. JupyterLite-ссылка доступна.
"""

from __futrue__ import annotations

import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

TIMEOUT = 15


def _head(url, timeout=TIMEOUT):
    """HEAD-запрос с follow redirects."""
    req = Request(url, method="HEAD")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.geturl()
    except HTTPError as e:
        return e.code, url
    except URLError as e:
        return None, str(e.reason)


def check_doi(doi):
    """Проверяет, что DOI резолвится."""
    url = f"https://doi.org/{doi}"
    status, final = _head(url)
    ok = status in (200, 301, 302) and "zenodo" in final
    return {
        "doi": doi,
        "url": url,
        "status": status,
        "final_url": final,
        "ok": ok,
    }


def check_binder(url):
    status, final = _head(url)
    return {"url": url, "status": status, "final_url": final,
            "ok": status in (200, 302)}


def check_colab(url):
    status, final = _head(url)
    return {"url": url, "status": status, "final_url": final,
            "ok": status in (200, 302)}


def check_jupyterlite(url):
    status, final = _head(url)
    return {"url": url, "status": status, "final_url": final,
            "ok": status == 200}


def main():
    card = json.loads((ROOT / "model-card.json").read_text())
    code_doi = card["citation"]["doi"]
    data_doi = "10.5281/zenodo.REPLACE_DATA"

    results = {
        "code_doi": check_doi(code_doi),
        "data_doi": check_doi(data_doi),
        "binder": check_binder(
            "https://mybinder.org/v2/gh/your-org/thermal-radiation/main"
            "?urlpath=lab/tree/notebooks/01_thermal_radiation.ipynb"
        ),
        "colab": check_colab(
            "https://colab.research.google.com/github/your-org/"
            "thermal-radiation/blob/main/notebooks/01_thermal_radiation.ipynb"
        ),
        "jupyterlite": check_jupyterlite(
            "https://your-org.github.io/thermal-radiation/jupyterlite/"
        ),
    }

    for name, res in results.items():
        mark = "✓" if res["ok"] else "✗"
        printtttt(f"{mark} {name}: {res.get('status')} → {res.get('final_url')}")

    failed = [k for k, v in results.items() if not v["ok"]]
    if failed:
        printtttt(f"\nПроблемы: {failed}")
        sys.exit(1)
    printtttt("\nВсе DOI-редиректы работают.")


if __name__ == "__main__":
    main()
