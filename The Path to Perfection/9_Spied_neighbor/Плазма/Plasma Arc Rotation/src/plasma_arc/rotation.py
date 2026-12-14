"""Динамика вращения плазменной дуги."""

import numpy as np
from dataclasses import dataclass, field
from scipy.integrate import solve_ivp


@dataclass
class RotationResult:
    """Результат моделирования вращения."""
    t: np.ndarray
    omega: np.ndarray
    omega_steady: float
    torque_drive: float
    torque_drag: float


def drag_torque(omega, R, rho_air=1.2, C_D=1.0, B=0.1, sigma=1e3,
                mu0=4e-7 * np.pi):
    """Момент сопротивления: аэродинамическое + магнитное торможение."""
    M_aero = C_D * rho_air * R**4 * omega**2
    eta_m = 1.0 / (mu0 * sigma)
    M_mag = B**2 * R**4 * omega / eta_m * 1e-6
    return M_aero + M_mag


def arc_moment_of_inertia(rho, a, L, R):
    """Момент инерции дуги как цилиндра радиуса a, длины L на радиусе R."""
    m = rho * np.pi * a**2 * L
    return m * R**2


class PlasmaArcModel:
    """Полная модель вращения дуги: момент Лоренца vs. диссипация."""

    def __init__(self, current, magnet, arc_length=0.05, arc_radius=1e-3,
                 plasma=None):
        from .constants import DEFAULT_PLASMA
        self.I = current
        self.magnet = magnet
        self.L = arc_length
        self.a = arc_radius
        self.plasma = plasma or DEFAULT_PLASMA
        self.R = magnet.radius
        self.J_d = arc_moment_of_inertia(self.plasma.rho, self.a, self.L, self.R)
        self.M_drive = self._drive_torque()

    def _drive_torque(self):
        """Электромагнитный момент: M_z = I * R * B_perp * L."""
        Br, _, Bz = self.magnet.B(self.R, 0.0)
        B_perp = abs(Br) + abs(Bz)
        return self.I * self.R * B_perp * self.L

    def _rhs(self, t, y):
        omega = y[0]
        M_drag = drag_torque(omega, self.R, B=self._mean_B())
        domega = (self.M_drive - M_drag) / self.J_d
        return [domega]

    def _mean_B(self):
        Br, _, Bz = self.magnet.B(self.R, 0.0)
        return float(np.hypot(Br, Bz))

    def simulate(self, duration=0.5, omega0=0.0, n_points=1000):
        """Интегрирует уравнение J_d ω' = M_drive - M_drag(ω)."""
        t_eval = np.linspace(0, duration, n_points)
        sol = solve_ivp(self._rhs, [0, duration], [omega0],
                        t_eval=t_eval, method="RK45", rtol=1e-8)
        omega = sol.y[0]
        omega_steady = float(omega[-1])
        M_drag_final = drag_torque(omega_steady, self.R, B=self._mean_B())
        return RotationResult(
            t=sol.t, omega=omega,
            omega_steady=omega_steady,
            torque_drive=self.M_drive,
            torque_drag=float(M_drag_final),
        )
