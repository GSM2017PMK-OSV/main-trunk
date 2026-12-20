import pytest

from thermal_radiation import __version__


@pytest.mark.network
def test_doi_redirects_live():
    """Требует сети. Запуск: pytest -m network."""
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_doi_redirects as chk

    card = __import__("json").loads(
        (ROOT / "model-card.json").read_text()
    )
    res = chk.check_doi(card["citation"]["doi"])
    if "REPLACE" in res["doi"]:
        pytest.skip("DOI ещё не опубликован")
    assert res["ok"], res


def test_script_exists():
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    assert (ROOT / "scripts/check_doi_redirects.py").exists()
