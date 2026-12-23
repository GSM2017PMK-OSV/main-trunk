"""USBL и LBL."""

import numpy as np


class USBL:
    """Буй с известной позицией + гидрофонная решётка."""

    def __init__(
        self,
        buoy_pos: np.ndarray,
        buoy_rot: np.ndarray,
        sigma_range: float,
        sigma_bearing: float,
        rng: np.random.Generator,
    ):
        self.buoy_pos = buoy_pos
        self.buoy_rot = buoy_rot
        self.sigma_range = sigma_range
        self.sigma_bearing = sigma_bearing
        self.rng = rng

    def measure(self, r_ned: np.ndarray):
        d_local = self.buoy_rot.T @ (r_ned - self.buoy_pos)
        R_true = np.linalg.norm(d_local)
        alpha = np.arctan2(d_local[1], d_local[0])
        beta = np.arcsin(np.clip(d_local[2] / R_true, -1, 1))
        R_m = R_true + self.sigma_range * self.rng.standard_normal()
        a_m = alpha + self.sigma_bearing * self.rng.standard_normal()
        b_m = beta + self.sigma_bearing * self.rng.standard_normal()
        return (R_m, a_m, b_m), R_true

    def to_ned(self, R_m: float, a_m: float, b_m: float) -> np.ndarray:
        d_local = R_m * np.array(
            [
                np.cos(a_m) * np.cos(b_m),
                np.sin(a_m) * np.cos(b_m),
                np.sin(b_m),
            ]
        )
        return self.buoy_pos + self.buoy_rot @ d_local


class LBL:
    """Донные транспондеры с известными координатами."""

    def __init__(self, beacons: np.ndarray, sigma_range: float, rng: np.random.Generator):
        self.beacons = beacons
        self.sigma_range = sigma_range
        self.rng = rng

    def measure(self, r_ned: np.ndarray):
        ranges = np.linalg.norm(self.beacons - r_ned, axis=1)
        z = ranges + self.sigma_range * self.rng.standard_normal(len(ranges))
        R = np.eye(len(ranges)) * self.sigma_range**2
        return z, R

    def trilaterate(self, ranges: np.ndarray, init: np.ndarray, iters: int = 10) -> np.ndarray:
        r = init.copy()
        for _ in range(iters):
            diff = r - self.beacons
            d = np.linalg.norm(diff, axis=1)
            H = diff / d[:, None]
            res = d - ranges
            dx, *_ = np.linalg.lstsq(H, -res, rcond=None)
            r = r + dx
        return r
