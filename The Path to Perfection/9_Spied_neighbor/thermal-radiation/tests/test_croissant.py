import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_croissant_files_exist():
    """Все Croissant-файлы на месте."""
    files = [
        ROOT / "data/croissant.json",
        ROOT / "data/croissant-sun.json",
        ROOT / "data/croissant-cmb.json",
    ]
    for f in files:
        assert f.exists(), f"Нет {f}"


def test_croissant_valid_json():
    """Croissant-файлы — валидный JSON."""
    for f in (ROOT / "data").glob("croissant*.json"):
        json.loads(f.read_text())


def test_croissant_context():
    """Главный Croissant содержит @context."""
    data = json.loads((ROOT / "data/croissant.json").read_text())
    assert "@context" in data
    assert data["@type"] == "sc:Dataset"


def test_croissant_mlcommons():
    """Валидация через mlcroissant (если установлен)."""
    mlc = pytest.importorskip("mlcroissant")
    for f in (ROOT / "data").glob("croissant*.json"):
        dataset = mlc.Dataset(str(f))
        assert dataset.metadata is not None


def test_croissant_distribution_fields():
    """Распределение содержит FileObject с contentUrl."""
    data = json.loads((ROOT / "data/croissant.json").read_text())
    for dist in data["distribution"]:
        assert dist["@type"] == "cr:FileObject"
        assert "contentUrl" in dist
        assert dist["encodingFormat"] == "text/csv"
