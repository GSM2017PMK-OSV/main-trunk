import numpy as np

from thermal_radiation import fitting, planck


def test_fit_temperature_and_scale():
    T_true, eps_true = 5778.0, 0.7
    lam = np.linspace(1e-7, 3e-6, 300)
    flux = eps_true * planck.B_lambda(lam, T_true)
    res = fitting.fit_temperature_and_scale(lam, flux)
    assert res["success"]
    assert np.isclose(res["T_fit"], T_true, rtol=1e-3)
    assert np.isclose(res["epsilon_fit"], eps_true, rtol=1e-2)


def test_fit_with_noise():
    rng = np.random.default_rng(0)
    T_true, eps_true = 5778.0, 1.0
    lam = np.linspace(1e-7, 3e-6, 200)
    flux = eps_true * planck.B_lambda(lam, T_true)
    flux_noisy = flux * (1.0 + rng.normal(0, 0.01, size=flux.shape))
    res = fitting.fit_temperature_and_scale(lam, flux_noisy)
    assert res["success"]
    assert abs(res["T_fit"] - T_true) / T_true < 0.05
