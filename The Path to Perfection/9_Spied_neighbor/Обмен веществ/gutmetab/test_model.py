"""[NEW] Tests. They check qualitative properties that the session's results rely on."""

import numpy as np
from gutmetab import (Params, critical_stress, equilibrate, hysteresis_sweep,
                      intervention_outcome)
from gutmetab.cusp import equilibria, is_bistable

HEALTHY = [0.9, 0.05, 0.2, 0.5, 0.3]


def test_states_stay_nonnegative():
    x = equilibrate(HEALTHY, 0.6, 0.5)
    assert np.all(x >= -1e-9)


def test_healthy_at_low_stress_high_fiber():
    assert equilibrate(HEALTHY, 1.0, 0.0)[1] < 0.3


def test_low_fiber_no_healthy_state():
    assert equilibrate(HEALTHY, 0.3, 0.0, 0.0, Params(dynamic_A=False))[1] > 1.0


def test_hysteresis_exists_at_medium_fiber():
    Ts = np.linspace(0, 2.5, 26)
    up, dn = hysteresis_sweep(0.6, Ts, Params(dynamic_A=False))
    assert np.max(np.abs(up[:, 1] - dn[:, 1])) > 0.5


def test_threshold_increases_with_fiber():
    a = critical_stress(0.5, 0.3)
    b = critical_stress(1.0, 0.3)
    assert b > a


def test_threshold_increases_with_akkermansia():
    assert critical_stress(0.6, 0.9) > critical_stress(0.6, 0.0)


def test_single_intervention_does_not_cure():
    assert intervention_outcome(1.0, 0.0, 0.0)[1] > 0.5  # fiber alone (moderate)


def test_strong_fiber_cures():
    assert intervention_outcome(3.0, 0.0, 0.0)[1] < 0.2


def test_combination_cures_where_parts_fail():
    assert intervention_outcome(2.0, 0.0, 1.0)[1] < 0.2
    assert intervention_outcome(1.0, 0.0, 1.0)[1] > 0.5


def test_cusp_bistability_condition():
    assert is_bistable(-3, 0.1) and not is_bistable(1, 0.1)
    assert len(equilibria(-3, 0.1)) == 3
