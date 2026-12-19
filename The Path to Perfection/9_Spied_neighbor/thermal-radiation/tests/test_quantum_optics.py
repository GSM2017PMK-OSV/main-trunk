import numpy as np

from thermal_radiation import quantum_optics


def test_g2_thermal_limit():
    # При n̄ → ∞ g⁽²⁾ → 2
    nu = 1e9
    T = 1e5
    g2 = quantum_optics.second_order_correlation(nu, T)
    assert np.isclose(g2, 2.0, rtol=1e-2)


def test_g2_quantum_regime():
    # При n̄ → 0 g⁽²⁾ → ∞ (антиbunching? нет — просто дробь растёт)
    nu = 1e15
    T = 10.0
    g2 = quantum_optics.second_order_correlation(nu, T)
    assert g2 > 2.0


def test_photon_variance_super_poisson():
    # Var(n) = n̄(n̄ + 1) > n̄ (суперпуассоновская)
    nu = 1e12
    T = 300.0
    var = quantum_optics.photon_number_variance(nu, T)
    nbar = quantum_optics.mean_photon_number(nu, T)
    assert var > nbar


def test_mandel_q_positive():
    nu = 1e12
    T = 300.0
    Q = quantum_optics.mandel_q_parameter(nu, T)
    assert Q > 0


def test_coherence_time_scales_inverse_T():
    t1 = quantum_optics.coherence_time_thermal(300.0)
    t2 = quantum_optics.coherence_time_thermal(600.0)
    assert np.isclose(t1 / t2, 2.0, rtol=1e-9)
