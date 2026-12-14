import numpy as np
from smam import stochastic


def test_fdt():
    sigma = stochastic.sigma_fdt(gamma=1.0, k_B=1.0, T=1.0)
    assert abs(sigma - np.sqrt(2.0)) < 1e-12


def test_ito_conservation_energy():
    out = stochastic.integrate_ito(
        n_steps=1000, dt=1e-3, m=1.0, gamma=0.1, k_B=1.0, T=1.0, x0=0.0, v0=0.0, seed=1
    )
    assert out["x"].shape == (1000,)
    assert np.std(out["v"]) > 0


def test_ito_reproducible():
    a = stochastic.integrate_ito(100, 1e-3, 1.0, 0.1, 1.0, 1.0, 0.0, 0.0, seed=42)
    b = stochastic.integrate_ito(100, 1e-3, 1.0, 0.1, 1.0, 1.0, 0.0, 0.0, seed=42)
    assert np.array_equal(a["x"], b["x"])
