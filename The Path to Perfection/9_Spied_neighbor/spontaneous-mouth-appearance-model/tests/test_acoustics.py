import numpy as np
from smam import acoustics


def test_pressure_impulse_peak_near_arrival():
    t_arr = 1.0
    r = 343.0
    c_s = 343.0
    peak_t = t_arr + 0.0  # = 1.0 + r/c = 2.0
    p_near = acoustics.pressure_impulse(1.2, c_s, 1e-6, r, t_arr + r / c_s, t_arr)
    p_far = acoustics.pressure_impulse(1.2, c_s, 1e-6, r, t_arr + 100.0, t_arr)
    assert abs(p_near) > abs(p_far)


def test_spl_monotonic():
    assert acoustics.sound_pressure_level(1.0) > acoustics.sound_pressure_level(0.1)


def test_arrival_time():
    assert abs(acoustics.arrival_time(343.0, 343.0) - 1.0) < 1e-12


def test_acoustic_duration():
    tau = acoustics.acoustic_duration(0.04, 343.0)
    assert 1e-5 < tau < 1e-3
