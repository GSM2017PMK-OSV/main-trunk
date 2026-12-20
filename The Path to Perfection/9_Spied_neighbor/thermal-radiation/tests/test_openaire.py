import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_openaire_exists():
    assert (ROOT / "openaire/metadata.xml").exists()


def test_openaire_valid_xml():
    tree = ET.parse(ROOT / "openaire/metadata.xml")
    root = tree.getroot()
    assert root.tag.endswith("record")


def test_openaire_identifier():
    tree = ET.parse(ROOT / "openaire/metadata.xml")
    root = tree.getroot()
    # ищем DOI
    found = False
    for elem in root.iter():
        if elem.tag.endswith("identifier") and elem.text:
            if elem.text.startswith("10."):
                found = True
    assert found


def test_openaire_creators():
    tree = ET.parse(ROOT / "openaire/metadata.xml")
    root = tree.getroot()
    creators = [
        e for e in root.iter()
        if e.tag.endswith("creatorName") and e.text
    ]
    assert len(creators) >= 1


def test_openaire_related_identifiers():
    tree = ET.parse(ROOT / "openaire/metadata.xml")
    root = tree.getroot()
    related = [
        e for e in root.iter()
        if e.tag.endswith("relatedIdentifier") and e.text
    ]
    assert len(related) >= 1
