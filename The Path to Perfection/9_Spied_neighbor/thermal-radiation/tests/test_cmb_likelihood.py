import numpy as np
import pytest

from thermal_radiation import cmb_likelihood, planck


def test_fit_cmb_synthetic():
    # Синтетические данные с T = 2.7255
    T_true = 2.7255
    nu_ghz = np.linspace(30, 600, 50)
    intensity = cmb_likelihood.planck_spectrum_cmb(nu_ghz, T_true)
    intensity = intensity / np.max(intensity)  # нормировка
    sigma = np.full_like(intensity, 1e-3)

    res = cmb_likelihood.fit_cmb_temperature(nu_ghz, intensity, sigma)
    assert res["success"]
    assert abs(res["T_fit"] - T_true) < 1e-3


def test_compare_planck2018():
    comp = cmb_likelihood.compare_with_planck2018(2.7255, 0.0006)
    assert comp["compatible_2sigma"]


def test_planck_spectrum_cmb_positive():
    nu_ghz = np.linspace(10, 1000, 100)
    B = cmb_likelihood.planck_spectrum_cmb(nu_ghz, 2.7255)
    assert np.all(B > 0)
