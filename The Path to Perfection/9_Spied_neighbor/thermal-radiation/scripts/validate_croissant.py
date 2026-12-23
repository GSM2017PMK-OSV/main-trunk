#!/usr/bin/env python
"""Валидация Croissant-метаданных через mlcroissant."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate_croissant(path):
    """Валидирует Croissant-файл."""
    try:
        import mlcroissant as mlc
    except ImportError:
        ("Установите: pip install mlcroissant")
        sys.exit(1)

    path = Path(path)
    if not path.exists():
        (f"Файл не найден: {path}")
        sys.exit(1)

    try:
        dataset = mlc.Dataset(str(path))
        metadata = dataset.metadata
        (f"✓ {path.name}: {metadata.name}")
        (f"  - записей: {len(metadata.record_sets)}")
        (f"  - файлов: {len(metadata.distribution)}")
        return True
    except Exception as e:
        (f"✗ {path.name}: {e}")
        return False


def validate_all():
    """Валидирует все Croissant-файлы в data/."""
    files = sorted((ROOT / "data").glob("croissant*.json"))
    if not files:
        ("Нет Croissant-файлов.")
        return 0
    ok = 0
    for f in files:
        if validate_croissant(f):
            ok += 1
    (f"\nВалидировано: {ok}/{len(files)}")
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(0 if validate_croissant(sys.argv[1]) else 1)
    sys.exit(validate_all())
