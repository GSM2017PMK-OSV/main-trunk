import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_uptimerobot_script_exists():
    assert (ROOT / "scripts/build_uptimerobot.py").exists()


def test_uptimerobot_config():
    path = ROOT / "uptimerobot-monitors.json"
    if not path.exists():
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, "scripts/build_uptimerobot.py"],
            cwd=ROOT,
            check=True,
        )
    data = json.loads(path.read_text())
    assert "monitors" in data
    assert len(data["monitors"]) >= 5
    for m in data["monitors"]:
        assert "friendly_name" in m
        assert "url" in m
        assert m["url"].startswith("http")
