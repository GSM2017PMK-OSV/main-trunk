import math

from treemap.cushion import cushion_normal, lambert, profile


def test_profile_edges_zero():
    assert profile(0.0) == 0.0
    assert profile(1.0) == 0.0
    assert abs(profile(0.5) - 1.0) < 1e-9


def test_normal_unit_length():
    n = cushion_normal(0.5, 0.5, (0, 0, 100, 100))
    ln = math.sqrt(sum(c * c for c in n))
    assert abs(ln - 1.0) < 1e-9


def test_lambert_bounds():
    v = lambert((0, 0, 1))
    assert 0.0 <= v <= 1.0
