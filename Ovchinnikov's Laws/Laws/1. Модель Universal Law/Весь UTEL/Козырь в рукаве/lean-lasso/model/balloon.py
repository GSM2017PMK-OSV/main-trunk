"""Модель хаотически вращающегося шара."""
import numpy as np
from .quaternion import Quaternion, random_quaternion


class Balloon:
    def __init__(self, mass, radius, pressure, thickness,
                 strength, contact_length, theta, sigma, rng=None):
        self.m = mass
        self.R = radius
        self.p = pressure
        self.t = thickness
        self.sigma_max = strength
        self.L = contact_length
        self.theta = theta
        self.sigma = sigma
        self.rng = rng or np.random.default_rng()

        self.q = random_quaternion(self.rng)
        self.omega = self.rng.normal(0, sigma, 3)
        self.center = np.array([0.0, 0.0, 1.5])
        self.velocity = np.zeros(3)
        self.r0 = np.array([radius, 0.0, 0.0])  # точка захвата

    def step(self, dt):
        # 1. Угловая скорость: ОУ-процесс
        dW = self.rng.normal(0, np.sqrt(dt), 3)
        self.omega += -self.theta * self.omega * dt + self.sigma * dW

        # 2. Кватернион
        self.q.integrate(self.omega, dt)

        # 3. Центр масс (свободное падение с сопротивлением)
        g = np.array([0, 0, -9.81])
        self.velocity += g * dt
        self.center += self.velocity * dt

    def capture_point(self):
        return self.q.rotate(self.r0) + self.center

    def max_tension(self):
        return 2 * self.sigma_max * self.t * self.L

    def stop_diameter(self):
        return 0.8 * 2 * self.R
