import pytest

from fredkin.stopping import OptimalStopping


def test_tau_positive_required():
    with pytest.raises(ValueError):
        OptimalStopping(1.0, 0.0, 1.0, tau=0.0)


def test_thresholds_ordering():
    res = OptimalStopping(u1=10.0, u2=9.0, sigma=1.0, tau=0.1).solve()
    assert 0.0 <= res.p_minus < 0.5 < res.p_plus <= 1.0


def test_analytic_thresholds():
    stop = OptimalStopping(10.0, 9.0, 1.0, 0.1)
    p_minus, p_plus = stop.analytic_thresholds()
    assert 0 < p_minus < 0.5 < p_plus < 1
