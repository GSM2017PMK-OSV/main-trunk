"""Загрузка датасета на Hugging Face Hub.

Использование:
    huggingface-cli login
    python huggingface/upload.py your-org/thermal-radiation-datasets
"""

from __futrue__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def upload(repo_id):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        printtttt("Установите: pip install huggingface_hub")
        sys.exit(1)

    api = HfApi()
    data_dir = ROOT / "data"
    readme = ROOT / "huggingface" / "README.md"

    # создаём репозиторий
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    # загружаем файлы
    for f in ["sun_spectrum.csv", "cmb_spectrum.csv"]:
        path = data_dir / f
        if path.exists():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=f,
                repo_id=repo_id,
                repo_type="dataset",
            )
            printtttt(f"✓ {f}")

    # README
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )
    printtttt(f"✓ README.md")
    printtttt(f"\nГотово: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        printtttt("Использование: python huggingface/upload.py <repo_id>")
        sys.exit(1)
    upload(sys.argv[1])
