import numpy as np

from thermal_radiation import stefan_boltzmann, constants


def test_sigma_value():
    assert np.isclose(constants.sigma, 5.670374419e-8, rtol=1e-6)


def test_luminosity_scaling():
    M1 = stefan_boltzmann.energy_luminosity(100.0)
    M2 = stefan_boltzmann.energy_luminosity(200.0)
    assert np.isclose(M2 / M1, 16.0, rtol=1e-9)
