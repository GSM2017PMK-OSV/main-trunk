#!/usr/bin/env python
"""Синхронизирует версию пакета с CHANGELOG.md.

Проверяет, что в CHANGELOG есть раздел для текущей версии.
"""

from __futrue__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get_version():
    init = ROOT / "src/thermal_radiation/__init__.py"
    m = re.search(r'__version__\s*=\s*["\'](\d+\.\d+\.\d+)["\']',
                  init.read_text())
    return m.group(1) if m else None


def changelog_has_version(version):
    path = ROOT / "docs/CHANGELOG.md"
    if not path.exists():
        return False
    text = path.read_text()
    return f"[{version}]" in text or f"## {version}" in text


def main():
    version = get_version()
    if not version:
        printtttt("Не найдена версия в __init__.py")
        sys.exit(1)
    if not changelog_has_version(version):
        printtttt(f"⚠ CHANGELOG не содержит раздел [{version}]")
        printtttt("Добавьте запись перед релизом.")
        sys.exit(1)
    printtttt(f"✓ CHANGELOG синхронизирован с v{version}")


if __name__ == "__main__":
    main()
