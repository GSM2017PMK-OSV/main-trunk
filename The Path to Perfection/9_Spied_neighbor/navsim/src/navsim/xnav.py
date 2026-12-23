"""XNAV: пульсарная навигация (глубокая космическая)."""

import numpy as np

# Модельные позиции пульсаров (единичные направления)
PULSARS = np.array(
    [
        [0.7071, 0.0, 0.7071],
        [-0.7071, 0.0, 0.7071],
        [0.0, 0.7071, 0.7071],
        [0.0, -0.7071, 0.7071],
    ],
    dtype=float,
)
PULSAR_PERIOD = 0.033  # с (пример, не реальный)


class XNAV:
    """Пульсарная навигация: измерения времени прихода импульсов."""

    def __init__(self, sigma_toa: float = 1e-7, rng=None):
        self.sigma_toa = sigma_toa
        self.rng = rng or np.random.default_rng(0)

    def measure(self, r_sc: np.ndarray, t: float) -> np.ndarray:
        """TOA: t_i = t + (n_i · r_sc)/c + шум."""
        c = 299792458.0
        toas = []
        for n in PULSARS:
            delta = np.dot(n, r_sc) / c
            toas.append(t + delta + self.sigma_toa * self.rng.standard_normal())
        return np.array(toas)

    def solve_position(self, toas: np.ndarray, t: float, r_init: np.ndarray, iters: int = 10) -> np.ndarray:
        """Least-squares: r = (H^T H)^{-1} H^T (c·(toas - t))."""
        c = 299792458.0
        r = r_init.copy()
        for _ in range(iters):
            H = PULSARS / c
            y = toas - t
            dx = np.linalg.lstsq(H, y, rcond=None)[0]
            r += dx
        return r
