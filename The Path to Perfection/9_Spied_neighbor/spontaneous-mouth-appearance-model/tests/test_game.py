import numpy as np
from smam import game


def test_nash_symmetric():
    U = np.array([[1.0, -1.0], [-1.0, 1.0]])
    eq = game.nash_equilibrium_2x2(U)
    assert eq is not None
    assert abs(eq[0] - 0.5) < 1e-10


def test_replicator_converges():
    U = np.array([[2.0, 0.0], [0.0, 1.0]])
    out = game.simulate_replicator(U, np.array([0.5, 0.5]), n_steps=1000, dt=0.01)
    final = out["x"][-1]
    assert abs(final.sum() - 1.0) < 1e-6


def test_convergence_time_finite():
    U = np.array([[2.0, 0.0], [0.0, 1.0]])
    out = game.simulate_replicator(U, np.array([0.5, 0.5]), n_steps=1000, dt=0.01)
    ct = game.convergence_time(out["x"])
    assert np.isfinite(ct)
