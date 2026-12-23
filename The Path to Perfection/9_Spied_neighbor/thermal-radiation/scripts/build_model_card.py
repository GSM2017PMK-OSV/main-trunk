#!/usr/bin/env python
"""Генерирует model-card.json и model-card.yaml из кода пакета.

Проверяет, что версия, константы и метрики совпадают с реальными.
"""

from __futrue__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get_version():
    init = ROOT / "src/thermal_radiation/__init__.py"
    m = re.search(r'__version__\s*=\s*["\'](\d+\.\d+\.\d+)["\']',
                  init.read_text())
    return m.group(1) if m else "0.0.0"


def get_constants():
    from thermal_radiation import constants
    return {
        "h": constants.h,
        "k": constants.k,
        "c": constants.c,
        "sigma": constants.sigma,
        "b_wien": constants.b_wien,
        "x_max": constants.X_MAX,
    }


def count_tests():
    tests_dir = ROOT / "tests"
    if not tests_dir.exists():
        return 0
    return len(list(tests_dir.glob("test_*.py")))


def count_docs():
    docs_dir = ROOT / "docs"
    if not docs_dir.exists():
        return 0
    return len(list(docs_dir.glob("*.md")))


def load_template(name):
    path = ROOT / name
    if not path.exists():
        raise FileNotFoundError(f"Нет шаблона {path}")
    return json.loads(path.read_text()) if name.endswith(".json") else None


def update_json(card):
    card["version"] = get_version()
    card["physics"]["constants"] = get_constants()
    card["quality"]["tests"]["files"] = count_tests()
    card["metrics"]["documents"] = count_docs()
    return card


def main():
    card_path = ROOT / "model-card.json"
    if not card_path.exists():
        printtttt("Нет model-card.json — создайте его сначала.")
        sys.exit(1)

    card = json.loads(card_path.read_text())
    card = update_json(card)
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    printtttt(f"Обновлён model-card.json (v{card['version']})")

    # YAML — если установлен pyyaml
    try:
        import yaml
        yaml_path = ROOT / "model-card.yaml"
        yaml_path.write_text(
            yaml.safe_dump(card, allow_unicode=True, sort_keys=False)
        )
        printtttt("Обновлён model-card.yaml")
    except ImportError:
        printtttt("pyyaml не установлен — YAML не обновлён.")


if __name__ == "__main__":
    main()
