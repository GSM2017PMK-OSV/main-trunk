import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[1]


def test_zenodo_valid():
    """`.zenodo.json` валиден по схеме."""
    schema = json.loads((ROOT / "schemas/zenodo.schema.json").read_text())
    data = json.loads((ROOT / ".zenodo.json").read_text())
    jsonschema.validate(instance=data, schema=schema)


def test_zenodo_license_mit():
    """Лицензия — MIT."""
    data = json.loads((ROOT / ".zenodo.json").read_text())
    assert data["license"] == "MIT"


def test_zenodo_upload_type_software():
    """Тип — software."""
    data = json.loads((ROOT / ".zenodo.json").read_text())
    assert data["upload_type"] == "software"


def test_zenodo_creators_not_empty():
    """Авторы указаны."""
    data = json.loads((ROOT / ".zenodo.json").read_text())
    assert len(data["creators"]) >= 1


def test_zenodo_related_identifiers():
    """Связанные идентификаторы — валидные URL."""
    data = json.loads((ROOT / ".zenodo.json").read_text())
    for rel in data.get("related_identifiers", []):
        if rel["scheme"] == "url":
            assert rel["identifier"].startswith("http")
