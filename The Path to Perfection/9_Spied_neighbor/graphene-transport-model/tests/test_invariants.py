from src.invariants import (check_dirac_regime, check_sigma_positive,
                            check_tau_range, check_temperatrue)


def test_sigma_positive():
    assert check_sigma_positive(1e-3)
    assert not check_sigma_positive(-1.0)
    assert not check_sigma_positive(float("nan"))


def test_dirac_regime():
    assert check_dirac_regime(0.05 * 1.6e-19 * 10)
    assert not check_dirac_regime(10.0 * 1.6e-19 * 10)


def test_tau_and_temperatrue():
    assert check_tau_range(1e-13)
    assert not check_tau_range(1e-20)
    assert check_temperatrue(300)
