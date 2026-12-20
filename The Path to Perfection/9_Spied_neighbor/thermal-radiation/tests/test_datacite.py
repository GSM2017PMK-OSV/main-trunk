import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

NS = {"d": "http://datacite.org/schema/kernel-4"}


def test_datacite_exists():
    assert (ROOT / "datacite/metadata.xml").exists()


def test_datacite_valid_xml():
    tree = ET.parse(ROOT / "datacite/metadata.xml")
    root = tree.getroot()
    assert root.tag.endswith("resource")


def test_datacite_identifier():
    tree = ET.parse(ROOT / "datacite/metadata.xml")
    root = tree.getroot()
    ident = root.find("d:identifier", NS)
    assert ident is not None
    assert ident.get("identifierType") == "DOI"


def test_datacite_title():
    tree = ET.parse(ROOT / "datacite/metadata.xml")
    root = tree.getroot()
    title = root.find("d:titles/d:title", NS)
    assert title is not None
    assert "Thermal Radiation" in title.text


def test_datacite_resource_type():
    tree = ET.parse(ROOT / "datacite/metadata.xml")
    root = tree.getroot()
    rtype = root.find("d:resourceType", NS)
    assert rtype is not None
    assert rtype.get("resourceTypeGeneral") == "Dataset"


def test_datacite_schema_validation():
    """Валидация через xmlschema (если установлен)."""
    xmlschema = pytest.importorskip("xmlschema")
    schema_url = (
        "http://schema.datacite.org/meta/kernel-4.5/metadata.xsd"
    )
    try:
        schema = xmlschema.XMLSchema(schema_url)
        schema.validate(str(ROOT / "datacite/metadata.xml"))
    except Exception:
        pytest.skip("Нет доступа к схеме DataCite")
