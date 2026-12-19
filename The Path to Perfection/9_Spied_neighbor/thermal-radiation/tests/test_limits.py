import numpy as np

from thermal_radiation import limits


def test_regime_classical():
    assert limits.regime(1e9, 300.0) == "classical"


def test_regime_quantum():
    assert limits.regime(1e15, 300.0) == "quantum"


def test_rj_error_small_in_classical():
    err = limits.relative_error_planck_vs_rj(1e9, 300.0)
    assert err < 1e-5


def test_wien_error_small_in_quantum():
    err = limits.relative_error_planck_vs_wien(1e15, 300.0)
    assert err < 1e-6
