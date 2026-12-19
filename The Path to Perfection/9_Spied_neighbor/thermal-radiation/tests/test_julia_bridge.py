import numpy as np
import pytest

juliacall = pytest.importorskip("juliacall")

from thermal_radiation import julia_bridge, planck


@pytest.mark.skipif(not julia_bridge._HAS_JULIA,
                    reason="Julia не установлена")
def test_julia_matches_numpy():
    nu = np.logspace(9, 15, 100)
    B_jl = julia_bridge.B_nu_julia(nu, 5778.0)
    B_np = planck.B_nu(nu, 5778.0)
    assert np.allclose(B_jl, B_np, rtol=1e-12)


@pytest.mark.skipif(not julia_bridge._HAS_JULIA,
                    reason="Julia не установлена")
def test_julia_wien_shift():
    lam_jl = julia_bridge.wien_shift_julia(5778.0)
    assert 4.9e-7 < lam_jl < 5.1e-7
