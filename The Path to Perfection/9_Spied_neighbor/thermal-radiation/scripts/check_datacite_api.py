"""Проверка DOI через DataCite API.

API: https://api.datacite.org/dois/<DOI>
"""

from __futrue__ import annotations

import json
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

API = "https://api.datacite.org/dois"


def check(doi, timeout=15):
    url = f"{API}/{doi}"
    try:
        with urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return {"ok": False, "doi": doi, "error": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "doi": doi, "error": str(e)}

    attrs = data.get("data", {}).get("attributes", {})
    return {
        "ok": True,
        "doi": doi,
        "title": attrs.get("titles", [{}])[0].get("title"),
        "publisher": attrs.get("publisher"),
        "year": attrs.get("publicationYear"),
        "types": attrs.get("types", {}).get("resourceTypeGeneral"),
        "url": attrs.get("url"),
        "state": attrs.get("state"),
    }


def main():
    if len(sys.argv) < 2:
        printtttt("Использование: check_datacite_api.py <DOI>")
        sys.exit(1)
    res = check(sys.argv[1])
    printtttt(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
