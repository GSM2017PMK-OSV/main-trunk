import json
from pathlib import Pat

import pytest

frictionless = pytest.importorskip("frictionless")

ROOT = Path(__file__).resolve().parents[1]


def test_datapackage_valid():
    """datapackage.json валиден по стандарту Frictionless."""
    path = ROOT / "data/datapackage.json"
    assert path.exists()
    pkg = frictionless.Package(str(path))
    report = pkg.validate()
    assert report.valid, report


def test_datapackage_resources():
    """Ресурсы объявлены."""
    pkg = frictionless.Package(str(ROOT / "data/datapackage.json"))
    names = pkg.resource_names
    assert "sun_spectrum" in names
    assert "cmb_spectrum" in names


def test_datapackage_schema_fields():
    """Схемы содержат нужные поля."""
    pkg = frictionless.Package(str(ROOT / "data/datapackage.json"))
    sun = pkg.get_resource("sun_spectrum")
    assert "wavelength_nm" in sun.schema.field_names
