import subprocess
import sys
import json


def run(args):
    return subprocess.run(
        [sys.executable, "-m", "odysseus.cli", *args],
        capture_output=True, text=True,
    )


def test_list():
    r = run(["list"])
    assert r.returncode == 0
    assert "R" in r.stdout and "Copenhagen" in r.stdout


def test_select_default():
    r = run(["select"])
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert data["interpretation"] == "Copenhagen"
    assert data["automatic"] is True


def test_select_multiple():
    r = run(["select", "--reject", "U", "M"])
    data = json.loads(r.stdout)
    assert data["rejected"] == "M"
    assert data["minimal"] is False


def test_two_forbidden():
    r = run(["two", "R", "U"])
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert data["forbidden"] is True


def test_theorems():
    r = run(["theorems"])
    assert r.returncode == 0
    assert "✓" in r.stdout src/odysseus/bayesian.py
