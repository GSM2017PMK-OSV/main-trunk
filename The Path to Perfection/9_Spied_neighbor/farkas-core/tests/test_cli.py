import json
import subprocess
import sys


def test_cli_solve_feasible():
    out = subprocess.run(
        [sys.executable, "-m", "farkas.cli", "solve",
         "--A", "1,0;0,1", "--b", "1,1"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0
    data = json.loads(out.stdout)
    assert data["kind"] == "feasible"
    assert data["check"]["ok"]


def test_cli_solve_infeasible():
    out = subprocess.run(
        [sys.executable, "-m", "farkas.cli", "solve",
         "--A", "1;-1", "--b", "-1,-1"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0
    data = json.loads(out.stdout)
    assert data["kind"] == "infeasible"
    assert data["check"]["ok"]


def test_cli_minimax():
    out = subprocess.run(
        [sys.executable, "-m", "farkas.cli", "minimax",
         "--M", "1,-1;-1,1"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0
    data = json.loads(out.stdout)
    assert data["status"] == "ok"
    assert data["minimax_equal"]
