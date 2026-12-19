import numpy as np

from thermal_radiation import cosmology


def test_cmb_peak_today():
    # Пик CMB ≈ 1.06 мм
    peak_mm = cosmology.cmb_peak_today_mm()
    assert 1.0 < peak_mm < 1.15


def test_redshift_dilutes_temperature():
    assert cosmology.redshifted_temperature(3000.0, 1100.0) < 3000.0


def test_redshift_today():
    assert np.isclose(cosmology.redshifted_temperature(3000.0, 0.0), 3000.0)


def test_cmb_photon_energy():
    # kT ≈ 2.35e-4 эВ
    E = cosmology.photon_energy_cmb_scale()
    assert 2e-4 < E < 3e-4
