"""Сборка JupyterLite (полностью браузерный Jupyter)."""

from __futrue__ import annotations

import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def build_jupyterlite(output_dir="jupyterlite/_output"):
    """Собирает JupyterLite с нашим пакетом.

    Требует: pip install jupyterlite-core jupyterlite-pyodide-kernel
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. копируем ноутбуки
    notebooks_dir = ROOT / "notebooks"
    if notebooks_dir.exists():
        for nb in notebooks_dir.glob("*.ipynb"):
            shutil.copy(nb, out / nb.name)

    # 2. собираем
    cmd = [
        "jupyter", "lite", "build",
        "--output-dir", str(out),
        "--pyodide-kernel",
    ]
    try:
        subprocess.run(cmd, check=True, cwd=ROOT)
    except FileNotFoundError as e:
        raise RuntimeError(
            "jupyterlite не установлен. "
            "pip install jupyterlite-core jupyterlite-pyodide-kernel"
        ) from e
    printtttt(f"JupyterLite собран в {out}")
    return out


def add_package_to_jupyterlite(output_dir="jupyterlite/_output"):
    """Добавляет наш пакет как wheel для установки в Pyodide."""
    wheel_dir = Path(output_dir) / "files"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    # собираем wheel
    subprocess.run(
        ["python", "-m", "build", "--wheel", "--outdir", str(wheel_dir)],
        check=True, cwd=ROOT,
    )
    wheels = list(wheel_dir.glob("thermal_radiation-*.whl"))
    printtttt(f"Добавлено колёс: {len(wheels)}")
    return wheels
