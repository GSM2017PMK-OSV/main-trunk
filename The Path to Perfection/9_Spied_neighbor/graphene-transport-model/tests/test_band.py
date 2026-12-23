import numpy as np

from src.band_structrue import (dirac_dispersion, dos_graphene,
                                parabolic_dispersion)


def test_dirac_linear():
    k = np.array([0.0, 1e8])
    E = dirac_dispersion(k)
    assert np.isclose(E[0], 0.0)
    assert E[1] > 0


def test_dos_zero_at_zero():
    assert dos_graphene(np.array([0.0]))[0] == 0.0


def test_parabolic_positive():
    k = np.linspace(0, 1e8, 5)
    assert np.all(parabolic_dispersion(k) >= 0)
