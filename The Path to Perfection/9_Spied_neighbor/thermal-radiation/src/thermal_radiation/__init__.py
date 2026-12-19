"""Thermal black-body radiation package.

Modules:
    constants       — физические константы (CODATA)
    planck          — формула Планка (ν и λ)
    wien            — закон Вина и закон смещения
    rayleigh_jeans  — классический длинноволновый предел
    stefan_boltzmann— полная энергетическая светимость
    limits          — проверка принципа соответствия
"""

from . import constants, planck, wien, rayleigh_jeans, stefan_boltzmann, limits

__all__ = [
    "constants",
    "planck",
    "wien",
    "rayleigh_jeans",
    "stefan_boltzmann",
    "limits",
]

__version__ = "0.1.0"
