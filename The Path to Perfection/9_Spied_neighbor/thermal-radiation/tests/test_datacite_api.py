from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_datacite_script_exists():
    assert (ROOT / "scripts/check_datacite_api.py").exists()


@pytest.mark.network
def test_datacite_live():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import check_datacite_api as chk

    res = chk.check("10.5281/zenodo.REPLACE_DATA")
    assert "doi" in res
