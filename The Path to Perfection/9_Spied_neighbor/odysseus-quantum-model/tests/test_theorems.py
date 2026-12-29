from odysseus.theorems import verify_all_theorems


def test_all_theorems_pass():
    reports = verify_all_theorems()
    assert len(reports) == 8
    for r in reports:
        assert r.passed, f"{r.name} FAILED: {r.detail}"


def test_theorem_names():
    names = [r.name for r in verify_all_theorems()]
    assert any("classification" in n for n in names)
    assert any("empirical" in n for n in names)
    assert any("Copenhagen" in n for n in names)
