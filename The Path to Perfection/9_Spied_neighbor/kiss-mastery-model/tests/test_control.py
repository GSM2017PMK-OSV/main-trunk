import numpy as np

from kiss_model.config import ModelConfig
from kiss_model.control import simulate_leader_follower


def test_follower_tracks_leader():
    cfg = ModelConfig(kp=2.0, kd=1.5, t_end=30.0)
    r = simulate_leader_follower(cfg)
    tail = r["error"][-500:]
    assert abs(tail.mean()) < 0.1


def test_error_finite():
    cfg = ModelConfig()
    r = simulate_leader_follower(cfg)
    assert np.all(np.isfinite(r["error"]))
