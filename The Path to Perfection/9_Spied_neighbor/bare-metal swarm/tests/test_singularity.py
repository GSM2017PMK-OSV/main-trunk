import math

import pytest
from swarm.singularity import (CapabilityCurve, SingularityTracker,
                               emergence_probability)


def test_capability_curve_update():
    c = CapabilityCurve(n_nodes=10)
    c.update(0.5)
    c.update(0.3)
    assert c.capability == 0.8
    assert len(c.history) == 2


def test_growth_rate():
    c = CapabilityCurve(n_nodes=10)
    c.update(1.0)
    c.update(2.0)
    assert c.growth_rate() == 1.0


def test_singularity_hyperbolic():
    t = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    assert abs(t.capability(0.0) - 0.01) < 1e-9
    assert abs(t.capability(50.0) - 0.02) < 1e-9


def test_singularity_at_tc():
    t = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    assert math.isinf(t.capability(100.0))


def test_reaches_threshold():
    t = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    assert t.reaches_threshold(1.0) == 99.0
    assert t.reaches_threshold(0.001) is None


def test_reaches_threshold_invalid():
    t = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    with pytest.raises(ValueError):
        t.reaches_threshold(0.0)


def test_emergence_probability_grows():
    p1 = emergence_probability(100)
    p2 = emergence_probability(1000)
    assert p2 > p1
    assert 0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0


def test_emergence_zero():
    assert emergence_probability(0) == 0.0
