import numpy as np
from thermal_radiation import 


def test_fraction_totals_to_one():
    T = 5778.0
    f1 = .fraction_below_wavelength(1e-4, T)  # почти всё
    assert np.isclose(f1, 1.0, atol=1e-3)


def test_fraction_band_consistency():
    T = 5778.0
    f_below = .fraction_below_wavelength(1e-6, T)
    f_above = .fraction_above_wavelength(1e-6, T)
    assert np.isclose(f_below + f_above, 1.0, atol=1e-6)


def test_photon_density_positive():
    assert .photon_number_density(300.0) > 0


def test_mean_photon_energy_wien_scale():
    # Средняя энергия фотона ~ 2.7 kT (порядок)
    T = 5778.0
    E = .mean_photon_energy(T)
    kT = 1.380649e-23 * T
    assert 1.0 * kT < E < 5.0 * kT
