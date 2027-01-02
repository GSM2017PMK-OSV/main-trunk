import json
import subprocess
import sys


def test_cli_solve():
    out = subprocess.check_output(
        [sys.executable, "-m", "fredkin.cli", "solve",
         "--u1", "10", "--u2", "9.9", "--tau", "0.05"],
        text=True,
    )
    data = json.loads(out)
    assert "p_minus" in data and "p_plus" in data
