import numpy as np
from cme.optimizer import OptimizerConfig
from cme.potential import Params, lnK


def _x0(p):
    return np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])


def test_benchmark_returns_all_methods():
    from scripts.benchmark import run_benchmark

    p = Params()
    cfg = OptimizerConfig(horizon=5.0, dt=0.05, max_iter=20)
    results = run_benchmark(x0=_x0(p), p=p, cfg=cfg)
    methods = {r.method for r in results}
    assert {"Nelder-Mead", "Powell", "L-BFGS-B"} <= methods
    for r in results:
        assert r.J >= 0.0
        assert r.time_s >= 0.0
