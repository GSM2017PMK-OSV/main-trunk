import numpy as np
from navsim.relativity import (clock_bias_from_relativity,
                               gravitational_time_dilation,
                               kinematic_time_dilation, sagnac_correction)


def test_gravitational_positive():
    dt = gravitational_time_dilation(26560e3, 86400.0)
    assert dt > 0  # на орбите быстрее


def test_kinematic_negative():
    dt = kinematic_time_dilation(3874.0, 86400.0)
    assert dt < 0  # движущийся медленнее


def test_total_gps_clock():
    # GPS: r ≈ 26560 км, v ≈ 3874 м/с
    total = gravitational_time_dilation(26560e3, 86400.0) + kinematic_time_dilation(3874.0, 86400.0)
    # ~38.5 мкс/сут
    assert 30e-6 < total < 50e-6


def test_sagnac_effect():
    r_sat = np.array([26560e3, 0.0, 0.0])
    r_rx = np.array([6378e3, 0.0, 0.0])
    # Если оба на оси X, Sagnac = 0
    assert abs(sagnac_correction(r_sat, r_rx)) < 1e-3
    r_rx2 = np.array([0.0, 6378e3, 0.0])
    assert abs(sagnac_correction(r_sat, r_rx2)) > 1.0  # метры


def test_clock_bias_meters():
    bias = clock_bias_from_relativity(26560e3, 3874.0, 1.0)
    assert 1000 < bias < 1e5  # метры за сутки
