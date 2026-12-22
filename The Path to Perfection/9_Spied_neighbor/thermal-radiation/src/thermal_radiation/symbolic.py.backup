"""Символьные выводы и проверки через SymPy.

Демонстрирует:
- вывод закона Стефана—Больцмана из формулы Планка;
- вывод закона смещения Вина (уравнение для x_max);
- предельные переходы Планк → Рэлей—Джинс и Планк → Вин.
"""

from __future__ import annotations

import sympy as sp


def derive_stefan_boltzmann():
    """Выводит σ = 2π⁵k⁴/(15h³c²) из интеграла Планка.

    ∫₀^∞ x³/(e^x − 1) dx = π⁴/15.
    """
    x = sp.symbols("x", positive=True)
    integral = sp.integrate(x ** 3 / (sp.exp(x) - 1), (x, 0, sp.oo))
    # integral = π⁴/15
    h, k, c = sp.symbols("h k c", positive=True)
    # u(ν) = (8πhν³/c³)/(e^{hν/kT} − 1); после замены x = hν/kT:
    # u_total = (8π/c³)(kT/h)⁴ ∫ x³/(e^x−1) dx · h
    # M = (c/4) u_total = σ T⁴
    sigma_expr = sp.simplify(
        (c / 4) * (8 * sp.pi / c ** 3) * (k / h) ** 4 * h * integral
    )
    return {
        "integral": integral,
        "sigma": sigma_expr,
        "expected": 2 * sp.pi ** 5 * k ** 4 / (15 * h ** 3 * c ** 2),
        "match": sp.simplify(sigma_expr - 2 * sp.pi ** 5 * k ** 4 / (15 * h ** 3 * c ** 2)) == 0,
    }


def derive_wien_shift():
    """Находит x_max из d/dx [x³/(e^x − 1)] = 0.

    Уравнение: 3(e^x − 1) − x e^x = 0  ⇔  x = 3(1 − e^{−x}).
    Решается численно: x_max ≈ 4.965114231744276.
    """
    x = sp.symbols("x", positive=True)
    f = x ** 3 / (sp.exp(x) - 1)
    df = sp.diff(f, x)
    # Упрощаем: числитель = 0
    numer = sp.simplify(sp.together(df).as_numer_denom()[0])
    x_max = sp.nsolve(numer, x, 4.9)
    return {
        "equation": numer,
        "x_max": float(x_max),
        "expected": 4.965114231744276,
        "match": abs(float(x_max) - 4.965114231744276) < 1e-9,
    }


def limit_rayleigh_jeans():
    """Проверяет lim_{x→0} x³/(e^x − 1) / x² = 1.

    Планк → Рэлей—Джинс при hν ≪ kT.
    """
    x = sp.symbols("x", positive=True)
    planck_factor = x ** 3 / (sp.exp(x) - 1)
    rj_factor = x ** 2
    ratio = sp.limit(planck_factor / rj_factor, x, 0)
    return {"limit": ratio, "ok": ratio == 1}


def limit_wien():
    """Проверяет lim_{x→∞} [x³/(e^x − 1)] / [x³ e^{−x}] = 1.

    Планк → Вин при hν ≫ kT.
    """
    x = sp.symbols("x", positive=True)
    planck_factor = x ** 3 / (sp.exp(x) - 1)
    wien_factor = x ** 3 * sp.exp(-x)
    ratio = sp.limit(planck_factor / wien_factor, x, sp.oo)
    return {"limit": ratio, "ok": ratio == 1}


def run_all():
    """Запускает все символьные проверки."""
    return {
        "stefan_boltzmann": derive_stefan_boltzmann(),
        "wien_shift": derive_wien_shift(),
        "rayleigh_jeans_limit": limit_rayleigh_jeans(),
        "wien_limit": limit_wien(),
    }
