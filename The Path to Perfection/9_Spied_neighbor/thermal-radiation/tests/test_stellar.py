import numpy as np

from thermal_radiation import stellar, planck


def test_solar_effective_temperature():
    T = stellar.solar_effective_temperature()
    assert 5700 < T < 5850  # ~5772 K


def test_eddington_roundtrip():
    L = 3.828e26
    R = 6.957e8
    T = stellar.eddington_temperature_relation(L, R)
    L2 = stellar.luminosity_from_Teff(T, R)
    assert np.isclose(L, L2, rtol=1e-10)


def test_limb_darkening():
    assert np.isclose(stellar.limb_darkening_law(1.0), 1.0)
    assert stellar.limb_darkening_law(0.0) < 1.0


def test_brightness_temperature_recovery():
    T_true = 5778.0
    lam = 5e-7
    flux = planck.B_lambda(lam, T_true)
    T_b = stellar.brightness_temperature(lam, flux)
    assert np.isclose(T_b, T_true, rtol=1e-6)


def test_stellar_colors_blue():
    assert stellar.stellar_colors(15000)[2] > stellar.stellar_colors(15000)[0]
