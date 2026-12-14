"""Физические константы и параметры плазмы."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalConstants:
    """Фундаментальные физические константы (СИ)."""
    mu0: float = 4e-7 * 3.141592653589793      # магнитная проницаемость вакуума
    kB: float = 1.380649e-23                    # постоянная Больцмана
    e: float = 1.602176634e-19                  # заряд электрона
    m_e: float = 9.1093837015e-31               # масса электрона
    m_i: float = 1.67262192369e-27              # масса протона (воздух ~28-30 а.е.м.)
    eps0: float = 8.8541878128e-12


@dataclass(frozen=True)
class PlasmaParameters:
    """Параметры плазмы (воздух при атмосферном давлении)."""
    rho: float = 1.2e-2          # плотность плазмы, кг/м³ (горячий ионизир. газ)
    T: float = 10000.0           # температура, K
    sigma: float = 1.0e3         # проводимость, См/м
    viscosity: float = 1.8e-4    # кинематическая вязкость, м²/с
    cp: float = 1000.0           # теплоёмкость, Дж/(кг·К)
    thermal_cond: float = 0.1    # теплопроводность, Вт/(м·К)
    gamma: float = 1.4           # показатель адиабаты


DEFAULT_PLASMA = PlasmaParameters()
