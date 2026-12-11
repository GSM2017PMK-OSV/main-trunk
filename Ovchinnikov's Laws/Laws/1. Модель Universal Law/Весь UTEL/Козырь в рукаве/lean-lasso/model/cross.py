"""Модель надувного креста: анизотропная инерция + концентраторы напряжения."""

import numpy as np

from .quaternion import random_quaternion


class InflatableCross:
    """
    Крест из двух пересекающихся цилиндрических лучей.
    Ось X — горизонтальный луч, ось Z — вертикальный луч.
    """

    def __init__(
        self, arm_length, arm_radius, mass, pressure, thickness, strength, contact_length, theta, sigma, rng=None
    ):
        self.L_arm = arm_length  # длина луча (от центра)
        self.r_arm = arm_radius  # радиус сечения луча
        self.m = mass
        self.p = pressure
        self.t = thickness
        self.sigma_max = strength
        self.L_contact = contact_length
        self.theta = theta
        self.sigma = sigma
        self.rng = rng or np.random.default_rng()

        # Анизотропный тензор инерции (два цилиндра крест-накрест)
        # I_цил_ось = 0.5*m_arm*r², I_цил_попер = m_arm*(3r²+L²)/12
        m_arm = mass / 2
        I_along = 0.5 * m_arm * arm_radius**2
        I_perp = m_arm * (3 * arm_radius**2 + (2 * arm_length) ** 2) / 12
        self.I = np.array([I_perp, I_perp, I_along])  # по x, y, z

        self.q = random_quaternion(self.rng)
        self.omega = self.rng.normal(0, sigma, 3)
        self.center = np.array([0.0, 0.0, 1.5])
        self.velocity = np.zeros(3)

        # Четыре конца лучей (точки захвата)
        L = arm_length
        self.tips = np.array(
            [
                [L, 0, 0],
                [-L, 0, 0],
                [0, 0, L],
                [0, 0, -L],
            ],
            dtype=float,
        )

    def step(self, dt):
        # 1. Свободное вращение с анизотропной инерцией (уравнение Эйлера)
        # I·dω/dt + ω×(I·ω) = M(t)
        I = self.I
        M = self.sigma * self.rng.normal(0, 1, 3) / np.sqrt(dt)
        cross_term = np.cross(self.omega, I * self.omega)
        domega = (M - cross_term) / I
        self.omega += domega * dt

        # 2. Кватернион
        self.q.integrate(self.omega, dt)

        # 3. Центр масс
        g = np.array([0, 0, -9.81])
        self.velocity += g * dt
        self.center += self.velocity * dt

    def capture_points(self):
        """Все четыре конца лучей в мировых координатах."""
        return np.array([self.q.rotate(t) for t in self.tips]) + self.center

    def nearest_tip(self):
        """Ближайший к петле конец луча (для проверки попадания)."""
        return self.capture_points()

    def max_tension_arm(self):
        """
        Для цилиндрического луча напряжение в 2 раза выше сферического:
        σ_окр = p·r/t  (а не p·r/(2t)).
        T_max = σ_max·t·L_contact / r_arm * r_arm = σ_max·t·L_contact
        """
        return self.sigma_max * self.t * self.L_contact

    def max_tension_junction(self):
        """
        В месте стыка лучей ('подмышка') концентратор напряжения K ≈ 3.
        T_max_junction = T_max_arm / K.
        """
        K = 3.0  # коэффициент концентрации
        return self.max_tension_arm() / K

    def stop_diameter(self):
        """Профильный стопор: не сжимать луч ниже 0.8 диаметра сечения."""
        return 0.8 * 2 * self.r_arm

    def slip_risk(self, lasso_center, lasso_radius):
        """
        Риск соскальзывания: если петля центрирована на луче,
        но не у основания — может соскользнуть к центру.
        Возвращает долю [0..1].
        """
        tips = self.capture_points()
        # расстояние от центра петли до ближайшего конца
        d = np.linalg.norm(tips - lasso_center, axis=1)
        d_min = d.min()
        # если петля ближе к центру креста, чем к концу — риск велик
        d_center = np.linalg.norm(self.center - lasso_center)
        if d_min < lasso_radius:
            return max(0.0, 1.0 - d_min / self.L_arm)
        return 1.0
