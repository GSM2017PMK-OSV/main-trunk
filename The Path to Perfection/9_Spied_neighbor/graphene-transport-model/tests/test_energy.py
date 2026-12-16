import numpy as np
from src.energy_balance import steady_drift, joule_heating, kinetic_energy

def test_drift_linear():
    assert np.isclose(steady_drift(1e3, 1.6e-19, 1e-30, 1e-13),
                      1e3*1.6e-19*1e-13/1e-30)

def test_heating_positive():
    assert joule_heating(1e5, 1e-30, 1e-13) > 0

def test_kinetic_positive():
    assert kinetic_energy(1e5, 1e-30) > 0
