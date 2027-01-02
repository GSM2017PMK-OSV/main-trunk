import pytest

from fredkin.stopping_continuous import ContinuousStopping


def test_continuous_solve():
    cs = ContinuousStopping(u1=10.0, u2=9.0, sigma=1.0, tau=0.1)
    res = cs.solve()
    assert res.A > 0
    assert 0 < res.p_minus < 0.5 < res.p_plus < 1


def test_continuous_validation():
    with pytest.raises(ValueError):
        ContinuousStopping(1.0, 0.0, 1.0, 0.0)
