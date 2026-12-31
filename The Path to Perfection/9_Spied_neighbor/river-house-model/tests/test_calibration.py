import numpy as np
from river_house.config import default_config
from river_house.calibration import calibrate, synthetic_observations


def test_calibration_recovers_r():
    cfg = default_config()
    obs = synthetic_observations(cfg, steps=60, seed=1)
    # портим начальное значение r у уклейки
    true_r = cfg.agents["ukleika"].r
    cfg.agents["ukleika"].r = true_r * 0.5

    res = calibrate(obs, cfg, keys=[("ukleika", "r")], steps=60, max_nfev=30)
    assert res.success or res.cost < 1e-2
    assert abs(cfg.agents["ukleika"].r - true_r) < 0.2


def test_synthetic_shape():
    cfg = default_config()
    obs = synthetic_observations(cfg, steps=20)
    assert obs.shape == (20, len(cfg.agents))
