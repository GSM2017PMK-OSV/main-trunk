import numpy as np
from taipan_model import default_parameters, simulate


def test_monotonic_decay():
    p = default_parameters()
    res = simulate(p)
    assert np.all(np.diff(res.V) <= 1e-12)
    assert np.all(np.diff(res.M) <= 1e-12)
    assert np.all(np.diff(res.L) <= 1e-12)
    assert np.all(np.diff(res.P) <= 1e-12)


def test_zero_dose_no_death():
    p = default_parameters()
    p = p.__class__(**{**p.__dict__, "dose_mg": 0.0})
    res = simulate(p)
    assert res.theta_A.min() > p.theta_crit
    assert res.F.min() > p.F_crit
    assert res.M.min() > p.M_crit


def test_high_dose_fast_death():
    p = default_parameters()
    p_low = p.__class__(**{**p.__dict__, "dose_mg": 1.0})
    p_high = p.__class__(**{**p.__dict__, "dose_mg": 200.0})
    from taipan_model import death_time
    t_low = death_time(simulate(p_low))["t_death"]
    t_high = death_time(simulate(p_high))["t_death"]
    assert t_high is not None
    assert t_low is None or t_high < t_low
