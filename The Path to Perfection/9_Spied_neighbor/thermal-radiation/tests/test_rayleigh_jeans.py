import numpy as np

from thermal_radiation import rayleigh_jeans, planck


def test_rj_longwave_limit():
    # При hν ≪ kT Рэлей—Джинс совпадает с Планком
    T = 300.0
    nu = 1e9  # x ≈ 1.6e-7
    Bp = planck.B_nu(nu, T)
    Brj = rayleigh_jeans.B_nu_rj(nu, T)
    assert np.isclose(Bp, Brj, rtol=1e-5)


def test_rj_diverges():
    # Интеграл Рэлея—Джинса расходится — проверяем рост
    T = 300.0
    nu = np.logspace(9, 15, 10_000)
    B = rayleigh_jeans.B_nu_rj(nu, T)
    # B ~ ν², поэтому интеграл до верхнего предела растёт как ν³
    assert B[-1] / B[0] > 1e6
