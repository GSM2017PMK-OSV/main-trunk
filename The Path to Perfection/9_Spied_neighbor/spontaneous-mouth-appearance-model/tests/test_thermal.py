import numpy as np
from smam import thermal


def test_entropy_production_positive():
    dS = thermal.entropy_production(1e-10)
    assert dS > 0


def test_heat_step_stability():
    T = np.zeros(10)
    out = thermal.heat_equation_step(T, kappa=1.0, rho=1.0, cp=1.0, dx=1.0, dt=0.1)
    assert np.allclose(out, 0.0)


def test_heat_step_unstable():
    try:
        thermal.heat_equation_step(np.zeros(10), 1.0, 1.0, 1.0, 1.0, 100.0)
        assert False
    except ValueError:
        pass


def test_landauer_positive():
    E = thermal.energy_cost_information(100, 300)
    assert E > 0
