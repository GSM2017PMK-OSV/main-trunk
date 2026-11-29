"""[NEW] Parameter recovery on synthetic data and a design-failure check."""

import numpy as np
from gutmetab.core import fit, simulate

TH = np.array([0.35, 0.30, 1.0, 1.6])


def _data(avar=True, n=40, seed=1):
    r = np.random.default_rng(seed)
    F0 = r.uniform(0.2, 3, n)
    F1 = r.uniform(0.2, 3, n)
    A = r.uniform(0, 1, n) if avar else np.full(n, 0.5)
    I0 = r.uniform(0, 1.5, n)
    Y = simulate(TH, F0, F1, A, I0) + r.normal(0, 0.05, (n, 11))
    return Y, F0, F1, A, I0


def test_recovers_parameters_with_good_design():
    est, se, cond = fit(*_data(True))
    assert np.allclose(est, TH, atol=[0.03, 0.03, 0.25, 0.1])
    assert cond < 1e3


def test_gamma_not_identifiable_without_akkermansia_variation():
    _, _, cond = fit(*_data(False))
    assert cond > 1e5  # beta and gamma are collinear: the design cannot test H2
