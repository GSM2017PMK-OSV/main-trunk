"""Модель лассо: траектория петли и проверка попадания."""
import numpy as np


class Lasso:
    def __init__(self, radius, mass, v_horse, v_throw, wind=(1.0, 0, 0)):
        self.rho = radius
        self.m = mass
        self.v0 = np.array([v_horse + v_throw, 0, 0])
        self.wind = np.array(wind, dtype=float)
        self.start = np.array([0.0, 0.0, 1.2])

    def position(self, t):
        g = np.array([0, 0, -9.81])
        return (self.start + self.v0 * t
                + 0.5 * g * t**2
                + self.wind * t)

    def hits(self, target, t):
        return np.linalg.norm(self.position(t) - target) < self.rho
