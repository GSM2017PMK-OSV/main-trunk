"""Эхолот: глубина по времени эха."""
import numpy as np

class EchoSounder:
    def __init__(self, sigma: float, seafloor_z: float,
                 rng: np.random.Generator):
        self.sigma = sigma
        self.seafloor_z = seafloor_z
        self.rng = rng

    def measure(self, r_ned: np.ndarray):
        depth = self.seafloor_z - r_ned[2]  # NED: z вниз
        z = np.array([depth + self.sigma * self.rng.standard_normal()])
        R = np.array([[self.sigma**2]])
        return z, R
