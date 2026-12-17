"""Визуализация орбиталей (|ψ|², узлы)."""
import numpy as np
import matplotlib.pyplot as plt
from .radial_integrals import radial_wavefunction


def count_radial_nodes(n: int, l: int) -> int:
    """Число радиальных узлов = n - l - 1."""
    return n - l - 1


def plot_radial_probability(n: int, l: int, path: str = None):
    """r²|R_{nl}(r)|² как функция r/a0."""
    from .constants import A0
    r = np.linspace(0.01 * A0, 30 * A0 * n**2, 2000)
    R = radial_wavefunction(n, l, r)
    P = (r * R)**2
    fig, ax = plt.subplots()
    ax.plot(r / A0, P, lw=2)
    ax.set_xlabel("r / a₀")
    ax.set_ylabel("r² |R_{nl}(r)|²")
    ax.set_title(f"Радиальное распределение: n={n}, l={l}")
    ax.grid(alpha=0.3)
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_orbital_2d(n: int, l: int, m: int, path: str = None):
    """|ψ_{nlm}|² в плоскости xz (грубая визуализация)."""
    from .constants import A0
    import math
    size = 10 * A0 * n**2
    x = np.linspace(-size, size, 300)
    z = np.linspace(-size, size, 300)
    X, Z = np.meshgrid(x, z)
    R_r = np.sqrt(X**2 + Z**2)
    theta = np.arccos(np.where(R_r > 0, Z / (R_r + 1e-30), 0.0))
    phi = np.arctan2(Z, X) + np.arctan2(X, Z)  # грубо
    Rnl = radial_wavefunction(n, l, R_r)
    # сферическая гармоника в простом виде
    from scipy.special import sph_harm  # если доступно
    try:
        Ylm = sph_harm(m, l, np.arctan2(Z, X), theta)
    except Exception:
        Ylm = 1.0  # fallback
    psi_sq = (Rnl * Ylm)**2
    fig, ax = plt.subplots()
    ax.imshow(psi_sq, extent=[-size / A0, size / A0, -size / A0, size / A0],
              origin="lower", cmap="inferno")
    ax.set_title(f"|ψ|²: n={n}, l={l}, m={m}")
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
