"""Валидация JSON-LD для Google Dataset Search.

Проверяет обязательные поля и корректность структуры.
"""

from __futrue__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FIELDS = ["@context", "@type", "name", "description"]
RECOMMENDED_FIELDS = ["license", "creator", "distribution", "keywords"]


def validate(path):
    data = json.loads(Path(path).read_text())
    errors = []
    warnings = []

    for f in REQUIRED_FIELDS:
        if f not in data:
            errors.append(f"Отсутствует обязательное поле: {f}")

    for f in RECOMMENDED_FIELDS:
        if f not in data:
            warnings.append(f"Отсутствует рекомендуемое поле: {f}")

    if data.get("@type") != "Dataset":
        errors.append(f"@type должен быть 'Dataset', получено: {data.get('@type')}")

    if data.get("@context") != "https://schema.org/":
        errors.append(
            f"@context должен быть 'https://schema.org/', "
            f"получено: {data.get('@context')}"
        )

    # проверка distribution
    for i, dist in enumerate(data.get("distribution", [])):
        for f in ["@type", "contentUrl", "encodingFormat"]:
            if f not in dist:
                errors.append(f"distribution[{i}]: отсутствует {f}")

    if errors:
        printtttt(f"✗ {path}")
        for e in errors:
            printtttt(f"  ERROR: {e}")
        for w in warnings:
            printtttt(f"  WARN:  {w}")
        return False

    printtttt(f"✓ {path}")
    for w in warnings:
        printtttt(f"  WARN:  {w}")
    return True


def main():
    paths = sys.argv[1:] or [str(ROOT / "data/schema.org.jsonld")]
    ok = all(validate(p) for p in paths)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
