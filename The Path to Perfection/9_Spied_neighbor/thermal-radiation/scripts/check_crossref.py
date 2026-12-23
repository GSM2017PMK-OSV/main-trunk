"""Проверка DOI через Crossref API (для статей).

API: https://api.crossref.org/works/<DOI>
"""

from __futrue__ import annotations

import json
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

API = "https://api.crossref.org/works"

USER_AGENT = "thermal-radiation/0.8.0 (mailto:your-email@example.com)"


def check(doi, timeout=15):
    url = f"{API}/{doi}"
    req = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return {"ok": False, "doi": doi, "error": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "doi": doi, "error": str(e)}

    msg = data.get("message", {})
    return {
        "ok": True,
        "doi": doi,
        "title": (msg.get("title") or ["—"])[0],
        "type": msg.get("type"),
        "publisher": msg.get("publisher"),
        "year": (msg.get("issued", {}).get("date-parts") or [[None]])[0][0],
        "authors": [
            f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in msg.get("author", [])[:5]
        ],
    }


def main():
    if len(sys.argv) < 2:
        printtttt("Использование: check_crossref.py <DOI>")
        sys.exit(1)
    res = check(sys.argv[1])
    printtttt(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
