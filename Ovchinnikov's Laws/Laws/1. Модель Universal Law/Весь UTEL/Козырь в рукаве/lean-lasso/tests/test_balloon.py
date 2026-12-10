import numpy as np
from model.balloon import Balloon


def make_balloon():
    return Balloon(0.005, 0.15, 1.05e5, 1e-4, 2e7, 0.05, 0.5, 2.0,
                   rng=np.random.default_rng(0))


def test_max_tension_positive():
    b = make_balloon()
    assert b.max_tension() > 0


def test_stop_diameter():
    b = make_balloon()
    assert abs(b.stop_diameter() - 0.24) < 1e-9


def test_step_changes_state():
    b = make_balloon()
    q0 = b.q.q.copy()
    c0 = b.center.copy()
    b.step(0.01)
    assert not np.allclose(b.q.q, q0) or not np.allclose(b.center, c0)lean-lasso
