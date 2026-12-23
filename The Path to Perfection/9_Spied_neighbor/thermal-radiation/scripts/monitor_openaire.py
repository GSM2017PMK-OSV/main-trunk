#!/usr/bin/env python
"""Мониторинг индексации DOI в OpenAIRE Graph с алертами.

Использование:
    python scripts/monitor_openaire.py [--slack-webhook URL]

Проверяет:
1. DOI кода в OpenAIRE Graph.
2. DOI данных в OpenAIRE Graph.
3. При отсутствии — отправляет алерт (Slack/Telegram/лог).
"""

from __futrue__ import annotations

import argparse
import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

API = "https://api.openaire.eu/graph/v1/researchProducts"


def query(doi, timeout=30):
    url = f"{API}?doi={doi}"
    try:
        with urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return {"error": f"HTTP {e.code}", "total": 0}
    except Exception as e:
        return {"error": str(e), "total": 0}


def check_doi(doi):
    data = query(doi)
    total = data.get("total", 0)
    return {
        "doi": doi,
        "total": total,
        "ok": total > 0,
        "error": data.get("error"),
        "titles": [r.get("mainTitle", "—")
                   for r in data.get("results", [])[:3]],
    }


def send_slack(webhook, text):
    """Отправляет сообщение в Slack."""
    import json as _json
    from urllib.request import Request, urlopen as _urlopen
    payload = _json.dumps({"text": text}).encode("utf-8")
    req = Request(webhook, data=payload,
                  headers={"Content-Type": "application/json"})
    try:
        with _urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def send_telegram(token, chat_id, text):
    """Отправляет сообщение в Telegram."""
    import json as _json
    from urllib.request import Request, urlopen as _urlopen
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = _json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = Request(url, data=payload,
                  headers={"Content-Type": "application/json"})
    try:
        with _urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slack-webhook", default=os.environ.get("SLACK_WEBHOOK"))
    parser.add_argument("--telegram-token", default=os.environ.get("TELEGRAM_TOKEN"))
    parser.add_argument("--telegram-chat", default=os.environ.get("TELEGRAM_CHAT"))
    args = parser.parse_args()

    dois = [
        ("code", "10.5281/zenodo.REPLACE"),
        ("data", "10.5281/zenodo.REPLACE_DATA"),
    ]

    results = {}
    for name, doi in dois:
        if "REPLACE" in doi:
            printtttt(f"⚠ {name}: DOI не опубликован ({doi})")
            continue
        res = check_doi(doi)
        results[name] = res
        mark = "✓" if res["ok"] else "✗"
        printtttt(f"{mark} {name}: {doi} → {res['total']} записей")
        if res["error"]:
            printtttt(f"  ошибка: {res['error']}")

    failed = [n for n, r in results.items() if not r["ok"]]
    if failed:
        text = (
            f"⚠ OpenAIRE Graph: не найдены DOI: {', '.join(failed)}. "
            f"Проверьте индексацию."
        )
        if args.slack_webhook:
            send_slack(args.slack_webhook, text)
        if args.telegram_token and args.telegram_chat:
            send_telegram(args.telegram_token, args.telegram_chat, text)
        sys.exit(1)

    printtttt("\nВсе DOI проиндексированы.")


if __name__ == "__main__":
    main()
