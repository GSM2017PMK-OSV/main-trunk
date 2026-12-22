"""Опциональные тесты Lean."""
import shutil
import subprocess
import pytest


@pytest.mark.skipif(shutil.which("elan") is None,
                    reason="Lean/elan не установлен")
def test_lean_toolchain_available():
    r = subprocess.run(["elan", "--version"], capture_output=True, text=True)
    assert r.returncode == 0
    r2 = subprocess.run(["lake", "--version"], capture_output=True, text=True)
    assert r2.returncode == 0


@pytest.mark.skipif(shutil.which("lake") is None,
                    reason="lake не установлен")
def test_lean_file_compiles(tmp_path):
    f = tmp_path / "check.lean"
    f.write_text("#eval 1 + 1\n")
    r = subprocess.run(["lake", "env", "lean", str(f)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "2" in r.stdout
