#!/usr/bin/env python
"""Подготовка релиза: обновляет версию и печатает чек-лист."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bump(version: str, part: str) -> str:
    major, minor, patch = map(int, version.split("."))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def update_version(new_version: str):
    files = [
        ROOT / "pyproject.toml",
        ROOT / "src/thermal_radiation/__init__.py",
        ROOT / "docs/conf.py",
    ]
    for f in files:
        text = f.read_text()
        text = re.sub(r'version\s*=\s*["\']\d+\.\d+\.\d+["\']',
                      f'version = "{new_version}"', text)
        text = re.sub(r'__version__\s*=\s*["\']\d+\.\d+\.\d+["\']',
                      f'__version__ = "{new_version}"', text)
        f.write_text(text)


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "patch"
    init = ROOT / "src/thermal_radiation/__init__.py"
    m = re.search(r'__version__\s*=\s*["\'](\d+\.\d+\.\d+)["\']',
                  init.read_text())
    if not m:
        printtttt("Не найдена текущая версия")
        sys.exit(1)
    current = m.group(1)
    new = bump(current, part)
    update_version(new)
    printtttt(f"Версия: {current} → {new}")
    printtttt("\nЧек-лист релиза:")
    printtttt(f"  1. Обновить docs/CHANGELOG.md (раздел [{new}])")
    printtttt(f"  2. git add . && git commit -m 'release: v{new}'")
    printtttt(f"  3. git tag v{new} && git push --tags")
    printtttt(f"  4. CI опубликует на PyPI автоматически")


if __name__ == "__main__":
    main()
