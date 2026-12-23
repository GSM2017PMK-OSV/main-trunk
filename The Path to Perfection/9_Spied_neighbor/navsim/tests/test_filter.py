import numpy as np
from navsim.filter import EKF


def make_ekf():
    x0 = np.zeros(18)
    x0[3:6] = [1.0, 0.0, 0.0]
    P0 = np.eye(18) * 1.0
    return EKF(x0, P0, 1e-3, 1e-2, 1e-5, 1e-4)


def test_predict_static():
    ekf = make_ekf()
    x_before = ekf.x.copy()
    ekf.predict(np.zeros(3), np.zeros(3), dt=0.01)
    assert np.allclose(ekf.x[0:3], x_before[0:3] + x_before[3:6] * 0.01)


def test_position_update_shrinks_cov():
    ekf = make_ekf()
    P_before = ekf.P[0, 0]
    H = np.zeros((3, 18))
    H[0:3, 0:3] = np.eye(3)
    ekf.update(np.array([0.5, 0.0, 0.0]), H, np.eye(3) * 0.01)
    assert ekf.P[0, 0] < P_before
    assert np.isclose(ekf.x[0], 0.5, atol=0.1)


def test_velocity_update():
    ekf = make_ekf()
    R_body = np.eye(3)
    ekf.update_velocity(np.array([1.0, 0.0, 0.0]), R_body, np.eye(3) * 0.01)
    assert np.linalg.norm(ekf.x[3:6] - np.array([1.0, 0.0, 0.0])) < 0.5
