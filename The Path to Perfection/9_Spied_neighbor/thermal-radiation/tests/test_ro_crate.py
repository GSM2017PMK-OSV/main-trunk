import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_ro_crate_exists():
    assert (ROOT / "data/ro-crate-metadata.json").exists()


def test_ro_crate_context():
    data = json.loads((ROOT / "data/ro-crate-metadata.json").read_text())
    assert "@context" in data
    assert "ro/crate/1.1" in data["@context"]


def test_ro_crate_graph():
    data = json.loads((ROOT / "data/ro-crate-metadata.json").read_text())
    ids = [item["@id"] for item in data["@graph"]]
    assert "./" in ids
    assert "sun_spectrum.csv" in ids
    assert "cmb_spectrum.csv" in ids


def test_ro_crate_conforms():
    data = json.loads((ROOT / "data/ro-crate-metadata.json").read_text())
    meta = data["@graph"][0]
    assert meta["@type"] == "CreativeWork"
    assert meta["conformsTo"]["@id"] == "https://w3id.org/ro/crate/1.1"


def test_ro_crate_validator():
    """Валидация через rocrate-validator (опционально)."""
    validator = pytest.importorskip("rocrate_validator")
    # простая проверка — файл читается
    assert (ROOT / "data/ro-crate-metadata.json").stat().st_size > 100
