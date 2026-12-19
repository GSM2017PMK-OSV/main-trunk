import numpy as np
import pytest

from thermal_radiation import planck, stefan_boltzmann, constants


def test_peak_wavelength_sun():
    # Солнце: T ≈ 5778 K → λ_max ≈ 501 нм
    lam = planck.peak_wavelength(5778.0)
    assert 4.9e-7 < lam < 5.1e-7


def test_stefan_boltzmann_consistency():
    # Интеграл Планка по ν должен давать σT⁴ / π (для B_nu)
    T = 1000.0
    nu = np.linspace(1e9, 1e15, 200_000)
    B = planck.B_nu(nu, T)
    integral = np.trapezoid(B, nu)
    # B_nu интегрируется в σT⁴/π
    expected = stefan_boltzmann.energy_luminosity(T) / np.pi
    assert np.isclose(integral, expected, rtol=1e-2)


def test_planck_positive():
    nu = np.logspace(9, 15, 100)
    B = planck.B_nu(nu, 300.0)
    assert np.all(B > 0)


def test_planck_zero_at_zero_frequency():
    assert planck.B_nu(0.0, 300.0) == 0.0


def test_wien_constant():
    assert np.isclose(constants.b_wien, 2.897771955e-3, rtol=1e-6)
