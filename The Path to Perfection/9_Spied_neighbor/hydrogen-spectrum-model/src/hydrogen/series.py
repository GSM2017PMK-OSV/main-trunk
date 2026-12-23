"""Spectral series: 1/λ = R_H (1/k^2 - 1/n^2), n > k.

All series — Лайман (k=1), Бальмер (k=2), Пашен (k=3),
Брэккет (k=4), Пфунд (k=5), Хамфри (k=6) — порождены
одной формулой; k задаёт нижний уровень.
"""

from .constants import R_H

# Именованные серии
SERIES = {
    1: "Lyman",
    2: "Balmer",
    3: "Paschen",
    4: "Brackett",
    5: "Pfund",
    6: "Humphreys",
}


def wavenumber(k: int, n: int) -> float:
    """Волновое число 1/λ, м^-1."""
    if k < 1 or n <= k:
        raise ValueError("Require 1 <= k < n")
    return R_H * (1.0 / k**2 - 1.0 / n**2)


def wavelength(k: int, n: int) -> float:
    """Длина волны, м."""
    return 1.0 / wavenumber(k, n)


def wavelength_nm(k: int, n: int) -> float:
    """Длина волны, нм."""
    return wavelength(k, n) * 1e9


def series_limit_nm(k: int) -> float:
    """Предел серии (n -> ∞), нм."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return 1e9 * (k**2 / R_H)


def series_lines(k: int, n_max: int = 20) -> list[dict]:
    """Список линий серии k от n=k+1 до n_max."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if n_max <= k:
        raise ValueError("n_max must be > k")
    out = []
    for n in range(k + 1, n_max + 1):
        out.append(
            {
                "series": SERIES.get(k, f"k={k}"),
                "k": k,
                "n": n,
                "wavelength_nm": wavelength_nm(k, n),
                "wavenumber": wavenumber(k, n),
            }
        )
    return out


def all_series(n_max: int = 12, k_max: int = 6) -> dict:
    """Полная система серий: {имя: [линии]}."""
    return {SERIES.get(k, f"k={k}"): series_lines(k, n_max) for k in range(1, k_max + 1)}


# Частные удобные обёртки
def balmer_lines(n_max: int = 12) -> list[dict]:
    """Серия Бальмера, k=2."""
    return series_lines(2, n_max)


def lyman_lines(n_max: int = 12) -> list[dict]:
    return series_lines(1, n_max)


def paschen_lines(n_max: int = 12) -> list[dict]:
    return series_lines(3, n_max)
