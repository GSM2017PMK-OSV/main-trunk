import numpy as np

from thermal_radiation import gravitational


def test_schwarzschild_radius_sun():
    M_sun = 1.98892e30
    rs = gravitational.schwarzschild_radius(M_sun)
    assert 2.9e3 < rs < 3.0e3  # ~2.95 км


def test_redshift_at_horizon_infinite():
    rs = 1.0
    z = gravitational.gravitational_redshift(1.0001, rs)
    assert z > 50  # почти бесконечное


def test_redshift_far_away_zero():
    rs = 1.0
    z = gravitational.gravitational_redshift(1e6, rs)
    assert z < 1e-6


def test_hawking_temperature_sun():
    M_sun = 1.98892e30
    T = gravitational.hawking_temperature(M_sun)
    assert T < 1e-6  # ~6e-8 K


def test_neutron_star_redshift():
    z = gravitational.neutron_star_redshift(1.4, 10.0)
    assert 0.1 < z < 1.0  # ~0.3


def test_hawking_peak_wavelength_positive():
    M_sun = 1.98892e30
    lam = gravitational.hawking_spectrum_peak(M_sun)
    assert lam > 0
