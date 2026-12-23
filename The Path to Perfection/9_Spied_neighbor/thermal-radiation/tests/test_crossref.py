from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_crossref_script_exists():
    assert (ROOT / "scripts/check_crossref.py").exists()


@pytest.mark.network
def test_crossref_live():
    """Проверяет известный DOI статьи (Planck 1901)."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import check_crossref as chk

    res = chk.check("10.1002/andp.19013090310")
    assert res["ok"], res
    assert "Planck" in str(res.get("authors", "")) or res.get("title")
