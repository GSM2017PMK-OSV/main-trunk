#!/usr/bin/env python
"""Управление GitHub Codespaces prebuild через gh CLI.

Использование:
    python scripts/manage_prebuild.py list
    python scripts/manage_prebuild.py create
    python scripts/manage_prebuild.py delete <id>
    python scripts/manage_prebuild.py status
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gh(args, check=True):
    """Вызов gh CLI."""
    try:
        result = subprocess.run(
            ["gh"] + args,
            capture_output=True, text=True, check=check, cwd=ROOT,
        )
        return result.stdout
    except FileNotFoundError:
        print("gh CLI не установлен. Установите: https://cli.github.com/")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Ошибка gh: {e.stderr}")
        if check:
            sys.exit(1)
        return ""


def list_prebuilds():
    """Список prebuild-ов."""
    out = _gh(["api", "/repos/{owner}/{repo}/codespaces/prebuilds"],
              check=False)
    if not out:
        print("Нет prebuild-ов или API недоступен.")
        return []
    try:
        data = json.loads(out)
        for item in data:
            print(
                f"• id={item.get('id')} "
                f"branch={item.get('branch')} "
                f"state={item.get('state')}"
            )
        return data
    except json.JSONDecodeError:
        print("Не удалось разобрать ответ.")
        return []


def create_prebuild():
    """Создаёт prebuild для ветки main."""
    out = _gh([
        "api", "-X", "POST",
        "/repos/{owner}/{repo}/codespaces/prebuilds",
        "-f", "branch=main",
        "-f", "devcontainer_path=.devcontainer/devcontainer.json",
    ])
    print("✓ Prebuild создан:")
    print(out)


def delete_prebuild(prebuild_id):
    """Удаляет prebuild по id."""
    _gh([
        "api", "-X", "DELETE",
        f"/repos/{{owner}}/{{repo}}/codespaces/prebuilds/{prebuild_id}",
    ])
    print(f"✓ Prebuild {prebuild_id} удалён")


def status():
    """Показывает статус prebuild-ов."""
    data = list_prebuilds()
    if not data:
        print("Prebuild-ы не найдены.")
        return
    ready = [d for d in data if d.get("state") == "ready"]
    print(f"\nГотово: {len(ready)}/{len(data)}")


def main():
    if len(sys.argv) < 2:
        print("Использование: manage_prebuild.py [list|create|delete|status]")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "list":
        list_prebuilds()
    elif cmd == "create":
        create_prebuild()
    elif cmd == "delete":
        if len(sys.argv) < 3:
            print("Использование: manage_prebuild.py delete <id>")
            sys.exit(1)
        delete_prebuild(sys.argv[2])
    elif cmd == "status":
        status()
    else:
        print(f"Неизвестная команда: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
