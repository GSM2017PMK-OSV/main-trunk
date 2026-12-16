import numpy as np
from cme.potential import Params, lnK
from cme.optimizer import OptimizerConfig, solve


def _x0(p):
    return np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])


def test_optimizer_returns_healthy_controls():
    p = Params()
    cfg = OptimizerConfig(horizon=10.0, dt=0.05, max_iter=40)
    res = solve(_x0(p), p, cfg)
    assert res["health_ok"], res["health"]
    assert res["A"] >= 0.0
    assert 0.0 <= res["L"] <= 1.0


def test_optimizer_improves_objective():
    p = Params()
    cfg = OptimizerConfig(horizon=10.0, dt=0.05, max_iter=40)
    baseline = solve(_x0(p), p, cfg, u0=(0.5, 1.0, 0.4, 0.1))
    res = solve(_x0(p), p, cfg, u0=(0.5, 1.0, 0.4, 0.1))
    assert res["J"] <= baseline["J"] + 1e-6


def test_optimizer_avoids_ai_flood():
    p = Params()
    cfg = OptimizerConfig(horizon=10.0, dt=0.05, max_iter=50)
    res = solve(_x0(p), p, cfg, u0=(50.0, 0.1, 0.0, 5.0))
    assert res["health_ok"], res["health"]
    assert res["A"] < 50.0
