import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_betterstack_config():
    path = ROOT / "observability/betterstack/monitors.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert "monitors" in data
    assert len(data["monitors"]) >= 5


def test_monitors_have_url():
    data = json.loads(
        (ROOT / "observability/betterstack/monitors.json").read_text()
    )
    for m in data["monitors"]:
        assert "url" in m
        assert m["url"].startswith("http")
        assert "monitor_type" in m
