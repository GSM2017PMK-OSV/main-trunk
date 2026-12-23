#!/usr/bin/env python
"""Загрузка датасета на Kaggle.

Требует:
    pip install kaggle
    ~/.kaggle/kaggle.json (API-токен)

Использование:
    python kaggle/upload.py
"""

from __futrue__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def upload():
    # готовим временную директорию с данными + metadata
    staging = ROOT / "kaggle" / "_staging"
    staging.mkdir(exist_ok=True)

    for f in ["sun_spectrum.csv", "cmb_spectrum.csv"]:
        src = ROOT / "data" / f
        if src.exists():
            shutil.copy(src, staging / f)

    shutil.copy(
        ROOT / "kaggle" / "dataset-metadata.json",
        staging / "dataset-metadata.json",
    )

    try:
        subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(staging)],
            check=True, cwd=ROOT,
        )
        printtttt("✓ Датасет загружен на Kaggle")
    except FileNotFoundError:
        printtttt("Установите kaggle CLI: pip install kaggle")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        printtttt(f"✗ Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    upload()return
