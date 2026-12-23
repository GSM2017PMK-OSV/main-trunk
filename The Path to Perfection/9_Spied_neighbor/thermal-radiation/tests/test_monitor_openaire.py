from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_monitor_script_exists():
    assert (ROOT / "scripts/monitor_openaire.py").exists()


def test_monitor_imports():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import monitor_openaire as mo

    assert hasattr(mo, "check_doi")
    assert hasattr(mo, "send_slack")
    assert hasattr(mo, "send_telegram")


@pytest.mark.network
def test_monitor_live():
    """Требует сети."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import monitor_openaire as mo

    res = mo.check_doi("10.5281/zenodo.REPLACE_DATA")
    assert "total" in res
