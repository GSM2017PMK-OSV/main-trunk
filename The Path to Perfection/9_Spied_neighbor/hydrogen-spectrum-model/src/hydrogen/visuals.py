"""Визуализация: уровни + серии + спектр."""
import matplotlib.pyplot as plt
import numpy as np
from .constants import E_I_EV
from .levels import energy_level
from .series import series_lines, series_limit_nm, SERIES


def plot_levels(n_max: int = 6, path: str = "levels.png"):
    """Диаграмма уровней энергии."""
    fig, ax = plt.subplots(figsize=(6, 8))
    for n in range(1, n_max + 1):
        E = energy_level(n)
        ax.hlines(E, 0, 1, colors="steelblue", lw=2)
        ax.text(1.02, E, f"n={n}  ({E:.2f} эВ)", va="center", fontsize=9)
    ax.axhline(0, color="gray", ls="--", label="E=0 (ионизация)")
    ax.set_ylabel("Энергия, эВ")
    ax.set_xlim(0, 1.4)
    ax.set_xticks([])
    ax.set_title("Уровни энергии водорода: $E_n=-13.6/n^2$ эВ")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_series_spectrum(k_max: int = 6, n_max: int = 12, path: str = "spectrum.png"):
    """Цветные линии всех серий на шкале длин волн."""
    fig, ax = plt.subplots(figsize=(10, 3))
    colors = ["#7b2d8e", "#e63946", "#2a9d8f", "#e9c46a", "#457b9d", "#6a4c93"]
    for idx, k in enumerate(range(1, k_max + 1)):
        lines = series_lines(k, n_max)
        for line in lines:
            lam = line["wavelength_nm"]
            if lam < 4000:  # обрезка для наглядности
                ax.axvline(lam, color=colors[idx % len(colors)], alpha=0.7, lw=1)
        ax.axvline(series_limit_nm(k), color=colors[idx % len(colors)],
                   ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Длина волны, нм")
    ax.set_yticks([])
    ax.set_title("Линейчатый спектр: все серии (Лайман … Хамфри)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_balmer_detail(n_max: int = 12, path: str = "balmer.png"):
    """Детальная серия Бальмера (видимая часть)."""
    lines = series_lines(2, n_max)
    fig, ax = plt.subplots(figsize=(8, 2.5))
    for line in lines:
        lam = line["wavelength_nm"]
        color = _visible_color(lam)
        ax.axvline(lam, color=color, lw=2.5)
        ax.text(lam, 1.05, f"{line['n']}→2", rotation=90,
                fontsize=7, ha="center", va="bottom", color=color)
    ax.axvline(series_limit_nm(2), color="black", ls="--", lw=1,
               label=f"предел 364.6 нм")
    ax.set_xlim(360, 700)
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("Длина волны, нм")
    ax.set_yticks([])
    ax.set_title("Серия Бальмера (видимая)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _visible_color(lam_nm: float) -> str:
    """Грубое приближение RGB по длине волны (видимый диапазон)."""
    if lam_nm < 440:
        return "#8b00ff"
    if lam_nm < 490:
        return "#0000ff"
    if lam_nm < 510:
        return "#00ffff"
    if lam_nm < 580:
        return "#00ff00"
    if lam_nm < 645:
        return "#ffff00"
    return "#ff0000"
