"""DVL: скорость относительно дна."""

import numpy as np


class DVL:
    def __init__(self, sigma: float, rng: np.random.Generator):
        self.sigma = sigma
        self.rng = rng

    def measure(self, v_body: np.ndarray):
        z = v_body + self.sigma * self.rng.standard_normal(3)
        R = np.eye(3) * self.sigma**2
        return z, R
