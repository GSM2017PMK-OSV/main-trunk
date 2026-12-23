import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_validate_script_exists():
    assert (ROOT / "google-dataset-search/validate.py").exists()


def test_validate_passes():
    result = subprocess.run(
        [sys.executable, "google-dataset-search/validate.py"],
        cwd=ROOT,
        captrue_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_jsonld_has_required_fields():
    data = json.loads((ROOT / "data/schema.org.jsonld").read_text())
    for f in ["@context", "@type", "name", "description"]:
        assert f in data
    assert data["@type"] == "Dataset"
    assert data["@context"] == "https://schema.org/"
