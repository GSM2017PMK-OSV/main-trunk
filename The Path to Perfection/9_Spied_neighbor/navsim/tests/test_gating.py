import numpy as np
from navsim.filter import EKF
from navsim.gating import GatedEKF, mahalanobis_distance


def test_mahalanobis_trivial():
    y = np.array([1.0, 0.0, 0.0])
    S = np.eye(3)
    assert abs(mahalanobis_distance(y, S) - 1.0) < 1e-9


def test_gating_rejects_outlier():
    ekf = EKF(np.zeros(18), np.eye(18), 1e-3, 1e-2, 1e-5, 1e-4)
    gated = GatedEKF(ekf, confidence=0.99)
    H = np.zeros((3, 18))
    H[0:3, 0:3] = np.eye(3)
    R = np.eye(3) * 0.01
    # нормальное измерение
    assert gated.update_safe(np.array([0.1, 0.0, 0.0]), H, R)
    # выброс
    assert not gated.update_safe(np.array([1000.0, 0.0, 0.0]), H, R)
    assert gated.rejected_count == 1
