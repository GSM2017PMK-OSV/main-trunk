"""Точные радиальные волновые функции водорода и интегралы.

R_{nl}(r) = (2/(n a0))^{3/2} sqrt((n-l-1)!/(2n (n+l)!))
            * (2r/(n a0))^l * exp(-r/(n a0))
            * L_{n-l-1}^{2l+1}(2r/(n a0))
"""
import math
import numpy as np
from .constants import A0


def laguerre(k: int, alpha: int, x: np.ndarray) -> np.ndarray:
    """Обобщённый полином Лагерра L_k^alpha(x)."""
    # Рекурсия
    L0 = np.ones_like(x, dtype=float)
    if k == 0:
        return L0
    L1 = 1 + alpha - x
    if k == 1:
        return L1
    for i in range(1, k):
        L2 = ((2 * i + 1 + alpha - x) * L1 - (i + alpha) * L0) / (i + 1)
        L0, L1 = L1, L2
    return L1


def radial_wavefunction(n: int, l: int, r: np.ndarray) -> np.ndarray:
    """R_{nl}(r) в СИ (м^-3/2). r — массив, м."""
    rho = 2.0 * r / (n * A0)
    norm = math.sqrt(
        (2.0 / (n * A0))**3 *
        math.factorial(n - l - 1) / (2 * n * math.factorial(n + l))
    )
    return norm * rho**l * np.exp(-rho / 2) * laguerre(n - l - 1, 2 * l + 1, rho)


def radial_integral(n1: int, l1: int, n2: int, l2: int,
                    power: int = 1, n_pts: int = 4000) -> float:
    """∫ R_{n1,l1}(r) * r^power * R_{n2,l2}(r) * r^2 dr.

    Для дипольных переходов power=1; для квадрупольных power=2.
    """
    # Подбираем масштаб интегрирования по n
    r_max = 40.0 * A0 * max(n1, n2)**2
    r = np.linspace(1e-30, r_max, n_pts)
    R1 = radial_wavefunction(n1, l1, r)
    R2 = radial_wavefunction(n2, l2, r)
    integrand = R1 * R2 * r**(power + 2)
    return float(np.trapezoid(integrand, r)) if hasattr(np, "trapezoid") \
        else float(np.trapz(integrand, r))
