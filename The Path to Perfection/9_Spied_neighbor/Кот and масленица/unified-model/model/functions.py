"""
ГИПОТЕЗЫ, а не данные из источников.
Эти функции нужны только для численных примеров.
Их замена на реальные данные — задача будущих исследований.
"""

import numpy as np


def S_hypothesis(lam, S0=0.5, k=1.0):
    """Энтропия траектории: логистическая гипотеза."""
    return S0 / (1 + np.exp(-k * (lam - 8.28)))


def d2S_dlam2(lam, h=1e-4):
    """Численная вторая производная S(λ)."""
    return (S_hypothesis(lam + h) - 2 * S_hypothesis(lam) + S_hypothesis(lam - h)) / h**2


def detC_hypothesis(mu):
    """det(C(μ)): линейная гипотеза."""
    return mu


def Cr_hypothesis(S):
    """Относительная энтропия когерентности: S как Cr."""
    return S
