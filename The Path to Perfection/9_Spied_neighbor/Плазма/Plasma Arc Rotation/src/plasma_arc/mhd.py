"""Стационарное МГД-равновесие вращающейся плазмы."""

import numpy as np
from scipy.integrate import solve_bvp


class HartmannFlow:
    """Течение Гартмана — МГД-аналог течения Пуазейля в канале.

    Используется как локальная модель течения плазмы в канале дуги.
    """

    def __init__(self, Ha: float):
        self.Ha = Ha

    def velocity_profile(self, y, y_wall=1.0):
        """Профиль скорости u(y) в канале [-y_wall, y_wall]."""
        Ha = self.Ha
        y = np.asarray(y, dtype=float)
        if Ha < 1e-6:
            return 1 - (y / y_wall) ** 2
        return (np.cosh(Ha) - np.cosh(Ha * y / y_wall)) / (np.cosh(Ha) - 1)


class MHDFlow:
    """Осесимметричное МГД-равновесие вращающейся дуги.

    Решает систему:
        rho * v_phi^2 / r = dp/dr - (J×B)_r
        eta * ∇²v_phi + (J×B)_phi = 0
        0 = -dp/dz + (J×B)_z
    """

    def __init__(self, plasma, field, current, arc_radius=1e-3):
        self.plasma = plasma
        self.field = field
        self.I = current
        self.a = arc_radius

    def solve_velocity(self, r_grid, omega0=0.0):
        """Решает уравнение для v_phi(r) = r * omega(r).

        Упрощённая 1D-модель: баланс вязкости и силы Лоренца.
        """
        eta = self.plasma.viscosity

        def ode(r, y):
            v, dv = y
            Br, _, Bz = self.field.B(r, 0.0)
            # J_z ~ I / (pi a^2), J_r ~ 0
            Jz = self.I / (np.pi * self.a**2)
            f_phi = Jz * Br
            # eta * (1/r d/dr(r dv/dr) - v/r^2) + f_phi = 0
            dv_dr = dv
            d2v_dr2 = (-f_phi / eta + dv / r - v / r**2)  # упрощённая форма
            return np.vstack([dv_dr, d2v_dr2])

        def bc(ya, yb):
            return np.array([ya[0] - omega0 * r_grid[0], yb[0] - 0.0])

        y0 = np.zeros((2, len(r_grid)))
        sol = solve_bvp(ode, bc, r_grid, y0, max_nodes=5000)
        return sol
