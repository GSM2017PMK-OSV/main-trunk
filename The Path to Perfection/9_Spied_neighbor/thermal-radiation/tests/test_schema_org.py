import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_schema_org_exists():
    assert (ROOT / "data/schema.org.jsonld").exists()


def test_schema_org_type():
    data = json.loads((ROOT / "data/schema.org.jsonld").read_text())
    assert data["@type"] == "Dataset"
    assert data["@context"] == "https://schema.org/"


def test_schema_org_distribution():
    data = json.loads((ROOT / "data/schema.org.jsonld").read_text())
    assert len(data["distribution"]) >= 2
    for d in data["distribution"]:
        assert d["@type"] == "DataDownload"
        assert d["encodingFormat"] == "text/csv"
        assert d["contentUrl"].startswith("http")


def test_schema_org_keywords():
    data = json.loads((ROOT / "data/schema.org.jsonld").read_text())
    assert "thermal radiation" in data["keywords"]
