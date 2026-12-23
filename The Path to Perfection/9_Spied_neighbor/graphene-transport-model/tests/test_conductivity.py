import numpy as np

from src.conductivity import (graphite_tensor, hall_tensor, sigma_graphene,
                              sigma_min)


def test_sigma_positive():
    assert sigma_graphene(0.1 * 1.602e-19, 1e-13) > 0


def test_sigma_min_value():
    assert np.isclose(sigma_min(), 4 * 1.602176634e-19**2 / (np.pi * 6.62607015e-34))


def test_hall_zero_B():
    t = hall_tensor(1e-3, 1e12, 0.0)
    assert np.allclose(t, 1e-3 * np.eye(2))


def test_graphite_anisotropy():
    t = graphite_tensor(1e5, 1e2)
    assert t[0, 0] > t[2, 2]
