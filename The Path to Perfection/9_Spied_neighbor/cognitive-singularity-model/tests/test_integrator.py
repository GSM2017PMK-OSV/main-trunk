import numpy as np
from csm import Params, State, simulate

def test_conservation_K_U_R():
    """K = U + R должно сохраняться (по построению)."""
    p = Params()
    tr = simulate(p, t_end=100.0, dt=0.05)
    residual = tr.K - (tr.U + tr.R)
    assert np.max(np.abs(residual)) < 1e-6

def test_no_nan():
    p = Params()
    tr = simulate(p, t_end=200.0, dt=0.05)
    for arr in (tr.K, tr.U, tr.R, tr.S):
        assert np.all(np.isfinite(arr))

def test_monotone_K():
    p = Params()
    tr = simulate(p, t_end=100.0, dt=0.05)
    dK = np.diff(tr.K)
    assert np.all(dK >= -1e-6)
