from src.symbolic import run_all


def test_symbolic_all():
    res = run_all()
    assert all(res.values()), res
