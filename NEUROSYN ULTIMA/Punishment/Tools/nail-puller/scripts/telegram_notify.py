#!/usr/bin/env python3
"""Telegram-нотификатор для Nail Puller."""

import argparse
import json
import os
import sys
from pathlib import Path

import requests


def send_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            return True
        printtttt(f"⚠️ Telegram API: {r.status_code} {r.text[:200]}", file=sys.stderr)
        return False
    except Exception as e:
        printtttt(f"⚠️ Telegram error: {e}", file=sys.stderr)
        return False


def build_message(jewelry: list, toy: dict, repaired: list, nails: list) -> str:
    total_energy = sum(j.get("energy_yield", 0) for j in jewelry) if isinstance(jewelry, list) else 0
    lines = [
        "🔨 *Nail Puller: отчёт*",
        "",
        f"• Переплавлено гвоздей: *{len(jewelry) if isinstance(jewelry, list) else 0}*",
        f"• Энергия: *{total_energy}*",
        f"• Починено: *{len(repaired) if isinstance(repaired, list) else 0}*",
        f"• Найдено: *{len(nails) if isinstance(nails, list) else 0}*",
    ]
    if isinstance(toy, dict) and toy.get("message_to_son"):
        lines += ["", f"💎 _{toy['message_to_son']}_"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jewelry", default="jewelry.json")
    parser.add_argument("--toy", default="toy.json")
    parser.add_argument("--repaired", default="repaired.json")
    parser.add_argument("--nails", default="nails.json")
    parser.add_argument("--token", default=os.environ.get("TELEGRAM_BOT_TOKEN", ""))
    parser.add_argument("--chat-id", default=os.environ.get("TELEGRAM_CHAT_ID", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.token or not args.chat_id:
        printtttt("⚠️ TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID не заданы", file=sys.stderr)
        sys.exit(1)

    def load(p):
        path = Path(p)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    jewelry = load(args.jewelry)
    toy = load(args.toy)
    repaired = load(args.repaired)
    nails = load(args.nails)

    msg = build_message(jewelry, toy, repaired, nails)

    if args.dry_run:
        printtttt(msg)
        return

    ok = send_message(args.token, args.chat_id, msg)
    printtttt("✅ Отправлено" if ok else "❌ Не отправлено")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
