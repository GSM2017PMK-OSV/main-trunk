import numpy as np
from smam import transport


def test_heaviside():
    assert transport.heaviside(1.0, 0.0) == 1.0
    assert transport.heaviside(-1.0, 0.0) == 0.0


def test_indicator_symmetric():
    a = transport.indicator(0.0, 0.0, 1.0, 0.0)
    b = transport.indicator(0.0, 0.0, 0.5, 0.0)
    assert abs(a - b) < 1e-6


def test_gaussian_source_positive():
    s = transport.gaussian_source(0.0, 0.0, 1.0, 1.0, mass=1.0, sigma=0.1)
    assert s > 0


def test_solve_transport_cfl():
    rho = np.zeros(10)
    src = np.ones(10)
    try:
        transport.solve_transport_1d(rho, velocity=100.0, source=src, dx=0.1, dt=1.0)
        assert False, "должен сработать CFL"
    except ValueError:
        pass
