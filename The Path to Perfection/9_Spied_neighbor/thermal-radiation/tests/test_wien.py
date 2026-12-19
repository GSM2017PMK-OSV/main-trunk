import numpy as np

from thermal_radiation import wien, planck


def test_wien_shortwave_limit():
    # При hν ≫ kT Виновская формула должна совпадать с Планком
    T = 300.0
    nu = 1e15  # x ≈ 160
    Bp = planck.B_nu(nu, T)
    Bw = wien.B_nu_wien(nu, T)
    assert np.isclose(Bp, Bw, rtol=1e-6)


def test_wien_shift_roundtrip():
    T = 5778.0
    lam = wien.wien_shift(T)
    assert np.isclose(wien.wien_shift_inverse(lam), T)
