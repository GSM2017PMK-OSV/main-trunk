import numpy as np
from cme.potential import Params, potential, gradient, phi, H_target, lnK


def test_potential_nonnegative():
    p = Params()
    rng = np.random.default_rng(0)
    for _ in range(100):
        X = np.abs(rng.normal(size=5))
        X[2] = rng.uniform(0, 1)
        X[3] = rng.uniform(0, lnK(p))
        assert potential(X, A=1.0, L=0.5, Ad=0.7, Ar=0.1, p=p) >= 0


def test_gradient_at_equilibrium_is_zero():
    p = Params()
    A, L = 1.0, 1.0
    F = U = phi(A, p)
    V = p.kappa * L / (p.kappa * L + p.rho * A)
    H = H_target(A, p)
    S = (p.eta / p.mu) * 1.0
    X = np.array([F, U, V, H, S])
    g = gradient(X, A, L, 1.0, 0.0, p)
    assert np.linalg.norm(g) < 1e-9


def test_h_target_decreasing_in_A():
    p = Params()
    assert H_target(0.0, p) > H_target(1.0, p) > H_target(10.0, p) > 0
