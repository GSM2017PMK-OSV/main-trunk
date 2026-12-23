"""Mahalanobis gating: отбраковка выбросов."""

import numpy as np


def mahalanobis_distance(y: np.ndarray, S: np.ndarray) -> float:
    """d² = y^T S^{-1} y."""
    return float(y @ np.linalg.inv(S) @ y)


def chi2_threshold(dof: int, confidence: float = 0.99) -> float:
    """Порог χ² для заданной доверительной вероятности."""
    from scipy.stats import chi2

    return float(chi2.ppf(confidence, dof))


class GatedEKF:
    """Обёртка над EKF с gating."""

    def __init__(self, ekf, confidence: float = 0.99):
        self.ekf = ekf
        self.confidence = confidence
        self.rejected_count = 0
        self.accepted_count = 0

    def update_safe(self, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> bool:
        y = z - H @ self.ekf.x
        S = H @ self.ekf.P @ H.T + R
        d2 = mahalanobis_distance(y, S)
        thr = chi2_threshold(len(z), self.confidence)
        if d2 > thr:
            self.rejected_count += 1
            return False
        self.ekf.update(z, H, R)
        self.accepted_count += 1
        return True

    @property
    def rejection_rate(self) -> float:
        total = self.rejected_count + self.accepted_count
        return self.rejected_count / total if total else 0.0
