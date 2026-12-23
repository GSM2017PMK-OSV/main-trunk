import numpy as np
from navsim.orbit import (hohmann_delta_v, kepler_to_rv, propagate_j2,
                          propagate_kepler, rv_to_kepler)


def test_kepler_roundtrip():
    a, e, i, raan, argp, nu = 7000e3, 0.01, 0.9, 0.5, 0.3, 1.0
    r, v = kepler_to_rv(a, e, i, raan, argp, nu)
    el = rv_to_kepler(r, v)
    assert np.isclose(el["a"], a, rtol=1e-6)
    assert np.isclose(el["e"], e, atol=1e-6)
    assert np.isclose(el["i"], i, atol=1e-6)


def test_circular_period():
    a = 7000e3
    r0, v0 = kepler_to_rv(a, 0.0, 0.0, 0.0, 0.0, 0.0)
    r1, v1 = propagate_kepler(r0, v0, 1000.0)
    assert np.isclose(np.linalg.norm(r0), np.linalg.norm(r1), rtol=1e-3)


def test_j2_stability():
    r0, v0 = kepler_to_rv(7000e3, 0.001, 0.9, 0.0, 0.0, 0.0)
    r1, _ = propagate_j2(r0, v0, 600.0, substeps=20)
    assert np.isclose(np.linalg.norm(r1), np.linalg.norm(r0), rtol=1e-2)


def test_hohmann_leo_geo():
    dv1, dv2 = hohmann_delta_v(6778e3, 42164e3)
    assert 2.3 < dv1 / 1000 < 2.6
    assert 1.4 < dv2 / 1000 < 1.6
