import numpy as np
from navsim.frames import (euler_to_rot, geodetic_to_ecef, quat_to_rot,
                           rot_to_euler, rot_to_quat)


def test_euler_roundtrip():
    for phi in np.linspace(-0.5, 0.5, 5):
        for theta in np.linspace(-0.5, 0.5, 5):
            for psi in np.linspace(-np.pi, np.pi, 5):
                R = euler_to_rot(phi, theta, psi)
                phi2, theta2, psi2 = rot_to_euler(R)
                assert np.isclose(phi, phi2, atol=1e-6)
                assert np.isclose(theta, theta2, atol=1e-6)
                assert np.isclose(psi, psi2, atol=1e-6)


def test_quat_roundtrip():
    R = euler_to_rot(0.1, -0.2, 0.3)
    q = rot_to_quat(R)
    R2 = quat_to_rot(q)
    assert np.allclose(R, R2, atol=1e-6)


def test_geodetic_ecef_norm():
    r = geodetic_to_ecef(0.0, 0.0, 0.0)
    assert np.isclose(np.linalg.norm(r), 6378137.0, atol=1.0)
