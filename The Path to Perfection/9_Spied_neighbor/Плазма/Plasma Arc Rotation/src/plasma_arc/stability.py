"""Критерии устойчивости плазменного шнура."""

import numpy as np


class StabilityCriteria:
    """Оценка МГД-устойчивостей: sausage, kink, Kelvin–Helmholtz."""

    def __init__(self, B, rho, I, a, L):
        self.B = B
        self.rho = rho
        self.I = I
        self.a = a
        self.L = L

    @property
    def v_A(self):
        """Альфвеновская скорость."""
        mu0 = 4e-7 * np.pi
        return self.B / np.sqrt(mu0 * self.rho)

    def sausage_growth(self):
        """Инкремент перетяжечной неустойчивости (m=0)."""
        return self.v_A / self.a

    def kink_current(self):
        """Критический ток Краскала для изгибной неустойчивости."""
        mu0 = 4e-7 * np.pi
        return 2 * np.pi * self.a * self.B / mu0

    def kink_growth(self):
        """Инкремент изгибной неустойчивости (m=1)."""
        I_K = self.kink_current()
        ratio = max(self.I / I_K, 0.0)
        return (self.v_A / self.L) * np.sqrt(ratio)

    def kelvin_helmholtz_growth(self, k, U):
        """Инкремент Кельвина–Гельмгольца на границе вращения."""
        rho1 = rho2 = self.rho
        mu0 = 4e-7 * np.pi
        sigma = 1e3
        omega2 = (rho1 * rho2 / (rho1 + rho2)**2) * (k * U)**2 \
                 - sigma * k**3 / (rho1 + rho2)
        return np.sqrt(max(omega2, 0.0))
