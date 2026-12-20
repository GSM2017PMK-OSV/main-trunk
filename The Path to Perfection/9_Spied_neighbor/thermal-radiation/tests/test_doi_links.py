from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_doi_links_doc():
    path = ROOT / "docs/DOI_LINKS.md"
    assert path.exists()
    text = path.read_text()
    assert "10.5281/zenodo" in text
    assert "Binder" in text
    assert "Colab" in text
    assert "JupyterLite" in text


def test_build_doi_links_script():
    assert (ROOT / "scripts/build_doi_links.py").exists()
