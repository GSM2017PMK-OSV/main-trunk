import numpy as np
import pytest

from thermal_radiation import inverse, planck


def test_fit_temperature_noiseless():
    T_true = 5778.0
    lam = np.linspace(1e-7, 3e-6, 200)
    flux = planck.B_lambda(lam, T_true)
    res = inverse.fit_temperature(lam, flux)
    assert res["success"]
    assert np.isclose(res["T_fit"], T_true, rtol=1e-3)


def test_fit_temperature_with_noise():
    T_true = 5778.0
    lam = np.linspace(1e-7, 3e-6, 200)
    flux, _ = inverse.add_synthetic_noise(lam, T_true, noise_level=0.02)
    res = inverse.fit_temperature(lam, flux)
    assert res["success"]
    assert abs(res["T_fit"] - T_true) / T_true < 0.05


def test_temperature_from_color_ratio():
    T_true = 5778.0
    lam1, lam2 = 4e-7, 7e-7
    f1 = planck.B_lambda(lam1, T_true)
    f2 = planck.B_lambda(lam2, T_true)
    T_est = inverse.temperature_from_color_ratio(lam1, lam2, f1, f2)
    # приближение Вина грубое, допускаем 15%
    assert abs(T_est - T_true) / T_true < 0.15


def test_invalid_inputs():
    with pytest.raises(ValueError):
        inverse.fit_temperature([-1e-7, 1e-7], [1.0, 2.0])
    with pytest.raises(ValueError):
        inverse.fit_temperature([1e-7, 2e-7], [-1.0, 2.0])


def test_color_ratio_degenerate():
    with pytest.raises(ValueError):
        inverse.temperature_from_color_ratio(5e-7, 5e-7, 1.0, 1.0)
