import numpy as np
from taipan_model import default_parameters, simulate, death_time, lethal_doses_in_bite
from taipan_model.antidote import with_antidote, without_antidote


def test_antidote_delays_or_prevents_death():
    p = default_parameters()
    p = p.__class__(**{**p.__dict__, "dose_mg": 100.0})
    res_no = simulate(p)
    info_no = death_time(res_no)

    p_ad = with_antidote(p, t0=5.0, clearance=0.2)
    res_ad = simulate(p_ad)
    info_ad = death_time(res_ad)

    assert info_no["t_death"] is not None
    assert info_ad["t_death"] is None or info_ad["t_death"] > info_no["t_death"]


def test_antidote_toggle_roundtrip():
    p = default_parameters()
    p2 = with_antidote(p, 10.0, 0.1)
    p3 = without_antidote(p2)
    assert p3.antidote_enabled is False


def test_n_scales_linearly_with_dose():
    p = default_parameters()
    n1 = lethal_doses_in_bite(10.0, p)
    n2 = lethal_doses_in_bite(20.0, p)
    assert np.isclose(n2 / n1, 2.0)


def test_death_time_monotone_in_dose():
    p = default_parameters()
    times = []
    for d in (5.0, 20.0, 80.0, 200.0):
        p2 = p.__class__(**{**p.__dict__, "dose_mg": d})
        info = death_time(simulate(p2))
        if info["t_death"] is not None:
            times.append(info["t_death"])
    assert times == sorted(times, reverse=True) or len(times) < 2
