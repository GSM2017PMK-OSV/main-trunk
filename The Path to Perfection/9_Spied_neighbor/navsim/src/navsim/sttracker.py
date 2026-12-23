"""Звёздный трекер: абсолютная ориентация в космосе."""

import numpy as np


class StarTracker:
    """Абсолютная ориентация по звёздам (без дрейфа)."""

    def __init__(self, sigma_arcsec: float = 5.0, rng=None):
        self.sigma_arcsec = sigma_arcsec
        self.rng = rng or np.random.default_rng(0)

    def measure(self, R_true: np.ndarray) -> np.ndarray:
        """Возвращает измеренную R (с шумом в угловых секундах)."""
        sigma_rad = np.deg2rad(self.sigma_arcsec / 3600.0)
        noise = sigma_rad * self.rng.standard_normal((3, 3))
        noise = 0.5 * (noise - noise.T)  # антисимметричная = поворот
        R_meas = R_true @ (np.eye(3) + noise)
        # ортогонализация (полярное разложение)
        U, _, Vt = np.linalg.svd(R_meas)
        R_meas = U @ Vt
        if np.linalg.det(R_meas) < 0:
            R_meas[:, -1] *= -1
        return R_meas
