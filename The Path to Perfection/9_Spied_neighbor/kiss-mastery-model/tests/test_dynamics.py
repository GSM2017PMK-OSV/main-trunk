import numpy as np

from kiss_model.config import ModelConfig
from kiss_model.dynamics import simulate_head


def test_head_decays_to_zero():
    cfg = ModelConfig(t_end=30.0)
    r = simulate_head(cfg, theta0=0.1)
    assert abs(r["theta"][-1]) < 1e-2, "damped oscillator should decay"


def test_head_finite():
    cfg = ModelConfig()
    r = simulate_head(cfg)
    assert np.all(np.isfinite(r["theta"]))
    assert np.all(np.isfinite(r["omega"]))
