import numpy as np
from src.core.optimizer import Optimizer
from src.core.state import SystemState


def test_lambdas():
    s = SystemState()
    inv = s.lambda_invariants()
    assert abs(inv["lambda3_dough_filling"] - 1.0) < 1e-6


def test_optimizer_runs():
    cfg = {
        "polarity": {"beta": 4.0, "w0": 0.1},
        "item": {"cook_min": [8, 10]},
    }
    weights = {k: 1/7 for k in ["mentalism", "correspondence", "vibration",
                                "polarity", "rhythm", "causality", "gender"]}
    opt = Optimizer(weights, cfg)
    res = opt.solve()
    assert res.success
