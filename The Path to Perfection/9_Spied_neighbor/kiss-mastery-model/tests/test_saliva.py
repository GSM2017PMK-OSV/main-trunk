import numpy as np

from kiss_model.config import ModelConfig
from kiss_model.saliva import simulate_saliva


def test_saliva_nonnegative():
    cfg = ModelConfig()
    r = simulate_saliva(cfg)
    assert np.all(r["s"] >= -1e-6)


def test_saliva_bounded():
    cfg = ModelConfig()
    r = simulate_saliva(cfg)
    assert np.all(r["s"] < 1.0), "saliva should not explode"
