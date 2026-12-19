import numpy as np

from thermal_radiation import statistics


def test_classical_limit_boltzmann():
    # При x ≪ 1 Бозе—Эйнштейн ≈ Больцман
    nu = 1e9
    T = 300.0
    assert statistics.check_classical_limit(nu, T)


def test_degeneracy_parameter():
    assert statistics.degeneracy_parameter(1e15, 300.0) > 100


def test_ratio_positive():
    nu = np.logspace(9, 15, 50)
    T = 300.0
    r = statistics.occupation_ratio(nu, T)
    assert np.all(r >= 1.0)
