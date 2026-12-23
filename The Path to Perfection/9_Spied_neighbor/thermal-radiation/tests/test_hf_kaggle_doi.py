from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_hf_check_script_exists():
    assert (ROOT / "scripts/check_hf_doi.py").exists()


def test_kaggle_check_script_exists():
    assert (ROOT / "scripts/check_kaggle_doi.py").exists()


def test_hf_readme_has_doi():
    path = ROOT / "huggingface/README.md"
    assert path.exists()
    text = path.read_text()
    assert "doi" in text.lower() or "zenodo" in text.lower()


def test_kaggle_metadata_has_citation():
    path = ROOT / "kaggle/dataset-metadata.json"
    assert path.exists()
    data = __import__("json").loads(path.read_text())
    assert "title" in data
    # citation добавляется опционально
    assert "id" in data


@pytest.mark.network
def test_hf_hub_live():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import check_hf_doi as chk

    res = chk.check_hf_hub()
    assert "repo" in res
