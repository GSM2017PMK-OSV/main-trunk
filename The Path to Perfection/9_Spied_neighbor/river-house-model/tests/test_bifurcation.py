import numpy as np
from river_house.config import default_config
from river_house.bifurcation import (
    numerical_jacobian, max_real_eigenvalue, bifurcation_scan, sensitivity
)
from river_house.state import State


def _state(cfg):
    names = list(cfg.agents.keys())
    s = State.zeros(names)
    for i, name in enumerate(names):
        s.h[i] = cfg.agents[name].home
        s.n[i] = cfg.agents[name].K * 0.5
        s.e[i] = 0.5
        s.p[i] = 0.3
    return s


def test_jacobian_shape():
    cfg = default_config()
    s = _state(cfg)
    J = numerical_jacobian(cfg, s)
    k = len(cfg.agents)
    assert J.shape == (3 * k, 3 * k)


def test_eigenvalue_is_finite():
    cfg = default_config()
    s = _state(cfg)
    J = numerical_jacobian(cfg, s)
    lam = max_real_eigenvalue(J)
    assert np.isfinite(lam)


def test_scan_returns_arrays():
    cfg = default_config()
    scan = bifurcation_scan(cfg, values=np.linspace(0, 0.05, 6))
    assert len(scan["values"]) == 6
    assert len(scan["lambda_max"]) == 6


def test_sensitivity_keys():
    cfg = default_config()
    sens = sensitivity(cfg)
    assert "lambda_max" in sens
    assert any(k[0] == "ukleika" for k in sens["derivatives"])
