import pytest
from universal_model.attack_probability import (attack_probability, required_f,
                                                required_f_gaussian)


def test_probability_bounds():
    assert 0.0 <= attack_probability(100, 50, 0.4) <= 1.0


def test_probability_monotone_in_f():
    p1 = attack_probability(100, 30, 0.4)
    p2 = attack_probability(100, 40, 0.4)
    assert p2 < p1


def test_required_f_achieves_target():
    N, p, target = 100, 0.4, 1e-9
    f = required_f(N, p, target)
    assert attack_probability(N, f, p) <= target


def test_original_claim_is_wrong():
    """Исходное f=33 при N=100, p=0.4 НЕ даёт 1e-9."""
    assert attack_probability(100, 33, 0.4) > 1e-9


def test_gaussian_approximation_close():
    N, p = 100, 0.4
    f_exact = required_f(N, p, 1e-9)
    f_approx = required_f_gaussian(N, p, 6.0)
    assert abs(f_exact - f_approx) <= 2


def test_invalid_inputs():
    with pytest.raises(ValueError):
        attack_probability(10, 11, 0.4)
    with pytest.raises(ValueError):
        attack_probability(10, 5, 1.5)
