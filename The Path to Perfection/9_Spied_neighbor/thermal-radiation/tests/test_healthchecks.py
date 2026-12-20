import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_healthchecks_config():
    path = ROOT / "observability/healthchecks/checks.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert "checks" in data
    assert len(data["checks"]) >= 5


def test_checks_have_schedule():
    data = json.loads(
        (ROOT / "observability/healthchecks/checks.json").read_text()
    )
    for check in data["checks"]:
        assert "schedule" in check
        assert "timeout" in check
        assert "slug" in check
