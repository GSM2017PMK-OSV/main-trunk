import numpy as np
from smam import epidemiology


def test_R0_definition():
    assert epidemiology.R0(0.3, 0.1) == 3.0


def test_extinction_subcritical():
    assert epidemiology.extinction_probability(0.1, 0.3) == 1.0


def test_extinction_supercritical():
    p = epidemiology.extinction_probability(0.6, 0.1)
    assert 0 < p < 1


def test_front_velocity_zero_when_beta_le_delta():
    assert epidemiology.fisher_kpp_front(1.0, 0.1, 0.1) == 0.0


def test_branching_positive():
    out = epidemiology.simulate_branching(100, 0.01, beta=0.3, delta=0.1, eta=0.01)
    assert np.all(out["N"] >= 0)
