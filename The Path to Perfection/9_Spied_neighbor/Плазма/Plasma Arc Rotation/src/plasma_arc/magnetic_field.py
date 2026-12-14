"""Модели магнитного поля тороидального магнита."""

import numpy as np
from abc import ABC, abstractmethod


class MagneticField(ABC):
    """Абстрактное магнитное поле B(r)."""

    @abstractmethod
    def B(self, r, z, phi=0.0):
        """Возвращает вектор B=(Br, Bphi, Bz) в цилиндрических координатах."""
        ...

    def __call__(self, r, z, phi=0.0):
        return self.B(r, z, phi)


class DipoleField(MagneticField):
    """Поле точечного магнитного диполя с моментом m вдоль оси z."""

    def __init__(self, moment: float, mu0: float = 4e-7 * np.pi):
        self.m = moment
        self.mu0 = mu0

    def B(self, r, z, phi=0.0):
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        R2 = r**2 + z**2
        R5 = np.maximum(R2, 1e-18) ** 2.5
        coef = self.mu0 * self.m / (4 * np.pi)
        Br = coef * 3 * r * z / R5
        Bz = coef * (2 * z**2 - r**2) / R5
        return Br, np.zeros_like(Br), Bz


class ToroidalField(MagneticField):
    """Поле намагниченного тора (кольца) — суперпозиция диполей вдоль окружности.

    Используется численное интегрирование по контуру тора.
    """

    def __init__(self, moment_density: float, radius: float,
                 n_segments: int = 64, mu0: float = 4e-7 * np.pi):
        self.lam = moment_density
        self.R = radius
        self.n = n_segments
        self.mu0 = mu0

    def B(self, r, z, phi=0.0):
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        Br = np.zeros_like(r, dtype=float)
        Bz = np.zeros_like(r, dtype=float)
        dphi = 2 * np.pi / self.n
        coef = self.mu0 * self.lam * self.R * dphi / (4 * np.pi)
        for k in range(self.n):
            phi_k = k * dphi
            x0, y0 = self.R * np.cos(phi_k), self.R * np.sin(phi_k)
            # вектор диполя ориентирован по нормали к кольцу (ось z)
            dx, dy = r * np.cos(phi) - x0, r * np.sin(phi) - y0
            dz = z
            R2 = dx**2 + dy**2 + dz**2
            R5 = np.maximum(R2, 1e-18) ** 2.5
            # проекции вектора на r и z
            Br += coef * 3 * dz * (dx * np.cos(phi) + dy * np.sin(phi)) / R5
            Bz += coef * (2 * dz**2 - (dx**2 + dy**2)) / R5
        return Br, np.zeros_like(Br), Bz


class ToroidalMagnet:
    """Удобная обёртка: тороидальный магнит с заданным моментом.

    По умолчанию — дипольное приближение с эффективным моментом.
    Для более точного поля — используйте ToroidalField.
    """

    def __init__(self, moment: float = 0.5, radius: float = 0.02,
                 use_exact: bool = False, n_segments: int = 64):
        self.moment = moment
        self.radius = radius
        self.use_exact = use_exact
        if use_exact:
            # эффективная плотность момента на единицу длины кольца
            lam = moment / (2 * np.pi * radius)
            self._field = ToroidalField(lam, radius, n_segments)
        else:
            self._field = DipoleField(moment)

    def B(self, r, z, phi=0.0):
        return self._field.B(r, z, phi)

    def __call__(self, r, z, phi=0.0):
        return self.B(r, z, phi)
