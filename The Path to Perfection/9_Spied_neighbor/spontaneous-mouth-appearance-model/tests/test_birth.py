import numpy as np
from smam import birth


def test_tunneling_probability_small():
    p = birth.tunneling_probability(mass=1e-6, field=1.0)
    assert 0.0 <= p <= 1.0


def test_tunneling_probability_zero_field():
    # при E→0 вероятность → 0
    p = birth.tunneling_probability(mass=1e-6, field=1e-30)
    assert p < 1e-10


def test_poisson_density_integrates_to_1():
    lam = 2.0
    ts = np.linspace(0, 20, 10000)
    integral = np.trapezoid([birth.birth_rate_poisson(lam, t) for t in ts], ts)
    assert abs(integral - 1.0) < 1e-3


def test_spawn_volume_probability_bounded():
    p = birth.spawn_volume_probability(1.0, 1e10)
    assert 0 <= p <= 1
