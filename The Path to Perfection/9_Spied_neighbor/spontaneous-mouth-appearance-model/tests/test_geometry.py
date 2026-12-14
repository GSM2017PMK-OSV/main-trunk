import numpy as np
from smam import geometry


def test_phi_inside():
    x = np.array([0.0, 0.0, 0.0])
    c = np.array([0.0, 0.0, 0.0])
    assert geometry.phi(x, c, 1.0) < 0


def test_phi_outside():
    x = np.array([2.0, 0.0, 0.0])
    c = np.array([0.0, 0.0, 0.0])
    assert geometry.phi(x, c, 1.0) > 0


def test_euler_characteristic():
    assert geometry.euler_characteristic(1) == 0
    assert geometry.euler_characteristic(2) == -1


def test_evolve_level_set():
    phi = np.zeros((5, 5))
    speed = np.ones_like(phi)
    grad = np.ones_like(phi)
    out = geometry.evolve_level_set(phi, speed, 0.1, grad)
    assert np.allclose(out, -0.1)


def test_volume_estimate():
    grid = np.array([[[-1.0, 1.0], [-1.0, 1.0]], [[-1.0, 1.0], [-1.0, 1.0]]])
    vol = geometry.volume_estimate(grid, dx=1.0)
    assert vol == 4.0 
