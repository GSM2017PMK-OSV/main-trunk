"""RTK-GNSS: позиция ровера с см-точностью."""

import numpy as np


class RTK:
    def __init__(self, sigma: float, rng: np.random.Generator):
        self.sigma = sigma
        self.rng = rng

    def measure(self, r_ned: np.ndarray):
        z = r_ned + self.sigma * self.rng.standard_normal(3)
        R = np.eye(3) * self.sigma**2
        return z, R
