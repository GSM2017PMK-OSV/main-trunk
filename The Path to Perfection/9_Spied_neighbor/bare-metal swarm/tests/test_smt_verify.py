import pytest
from swarm.smt_verify import verify_patch_smt, Z3_AVAILABLE

pytestmark = pytest.mark.skipif(not Z3_AVAILABLE, reason="z3-solver not installed")


def test_correct_patch():
    r = verify_patch_smt("(x * 100) // 2500", "(x * 4) // 100")
    assert r.ok


def test_buggy_patch():
    r = verify_patch_smt("x // 2500", "(x * 100) // 2500")
    assert not r.ok
    assert r.counterexample is not None
    assert r.counterexample["x"] > 0


def test_buggy_patch_finds_ce():
    r = verify_patch_smt("x // 2500", "(x * 100) // 2500")
    assert not r.ok
    x = r.counterexample["x"]
    assert (x * 100) // 2500 != x // 2500
