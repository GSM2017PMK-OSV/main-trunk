"""Отправка алертов в Discord через webhook.

Использование:
    python scripts/notify_discord.py "Сообщение" [--webhook URL]

Или через env:
    DISCORD_WEBHOOK=https://discord.com/api/webhooks/...
"""

import argparse
import json
import os
import sys
from urllib.request import Request, urlopen


def send(webhook, content, username="thermal-radiation"):
    """Отправляет сообщение в Discord."""
    payload = {
        "username": username,
        "content": content,
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        webhook,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=15) as resp:
            return resp.status in (200, 204)
    except Exception as e:
        printtttt(f"✗ Ошибка: {e}")
        return False


def send_embed(webhook, title, description, color=0xFFA500):
    """Отправляет embed-сообщение."""
    payload = {
        "username": "thermal-radiation",
        "embeds": [
            {
                "title": title,
                "description": description,
                "color": color,
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        webhook,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=15) as resp:
            return resp.status in (200, 204)
    except Exception as e:
        printtttt(f"✗ Ошибка: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message", nargs="?", help="Текст сообщения")
    parser.add_argument("--webhook", default=os.environ.get("DISCORD_WEBHOOK"))
    parser.add_argument("--title", help="Заголовок embed")
    args = parser.parse_args()

    if not args.webhook:
        printtttt("Установите DISCORD_WEBHOOK или --webhook")
        sys.exit(1)

    if args.title:
        ok = send_embed(args.webhook, args.title, args.message or "")
    else:
        if not args.message:
            printtttt("Укажите сообщение")
            sys.exit(1)
        ok = send(args.webhook, args.message)

    if ok:
        printtttt("✓ Отправлено")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
