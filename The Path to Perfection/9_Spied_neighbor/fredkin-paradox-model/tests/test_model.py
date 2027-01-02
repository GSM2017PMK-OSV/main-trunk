import numpy as np
from fredkin.model import UtilityModel, ObservationModel, expected_time_to_distinguish


def test_utility_delta():
    m = UtilityModel(u1=10.0, u2=9.0)
    assert m.delta == 1.0
    assert m.best == 10.0


def test_observation_shape():
    om = ObservationModel(sigma=2.0)
    rng = np.random.default_rng(0)
    s = om.sample(5.0, rng, n=1000)
    assert s.shape == (1000,)
    assert abs(s.mean() - 5.0) < 0.2


def test_expected_time():
    t = expected_time_to_distinguish(delta=1.0, sigma=1.0)
    assert t == 1.0
    assert expected_time_to_distinguish(0.0, 1.0) == float("inf")
