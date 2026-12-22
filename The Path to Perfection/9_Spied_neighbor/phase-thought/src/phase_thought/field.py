"""Поле фаз: модель Курамото, порядок R — сжатое представление."""

from __futrue__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class PhaseField:
    """Ансамбль из N фаз. R = |(1/N) Σ e^{iθ_i}| — сжатый смысл."""
    thetas: np.ndarray
    omegas: np.ndarray
    K: float = 1.0
    dt: float = 0.01

    @classmethod
    def random(cls, n: int = 64, omega_mean: float = 0.3,
               omega_std: float = 0.1, K: float = 1.0,
               seed: int | None = None) -> "PhaseField":
        rng = np.random.default_rng(seed)
        thetas = rng.uniform(0, 2 * np.pi, size=n)
        omegas = rng.normal(omega_mean, omega_std, size=n)
        return cls(thetas=thetas, omegas=omegas, K=K)

    @property
    def order(self) -> float:
        """R = |(1/N) Σ e^{iθ_i}| ∈ [0, 1]."""
        return float(np.abs(np.mean(np.exp(1j * self.thetas))))

    @property
    def mean_phase(self) -> float:
        """Средняя фаза (симметрия сдвига)."""
        return float(np.angle(np.mean(np.exp(1j * self.thetas))))

    def is_collapsed(self, eps: float = 0.1) -> bool:
        """Коллапс = потеря порядка."""
        return self.order < eps

    def is_synchronized(self, eps: float = 0.9) -> bool:
        """Синхронизация = ясная мысль."""
        return self.order > eps

    def step(self, noise: float = 0.0,
             rng: np.random.Generator | None = None) -> None:
        """Один шаг модели Курамото (явный Эйлер)."""
        diff = self.thetas[None, :] - self.thetas[:, None]  # θ_j − θ_i
        coupling = (self.K / len(self.thetas)) * np.sum(np.sin(diff), axis=1)
        dtheta = self.omegas + coupling
        self.thetas = self.thetas + dtheta * self.dt
        if noise > 0.0:
            if rng is None:
                rng = np.random.default_rng()
            self.thetas = self.thetas + rng.normal(0.0, noise, size=self.thetas.shape)

    def run(self, n_steps: int, noise: float = 0.0,
            seed: int | None = None) -> dict:
        """Прогон: траектория порядка R(t)."""
        rng = np.random.default_rng(seed)
        orders = np.zeros(n_steps + 1)
        orders[0] = self.order
        for t in range(n_steps):
            self.step(noise=noise, rng=rng)
            orders[t + 1] = self.order
        return {
            "orders": orders,
            "thetas_final": self.thetas.copy(),
            "K": self.K,
            "noise": noise,
            "N": len(self.thetas),
        }

    def shift_all(self, c: float) -> None:
        """Симметрия: сдвиг всех фаз не меняет R."""
        self.thetas = self.thetas + c

    def __repr__(self) -> str:
        state = "COLLAPSED" if self.is_collapsed() else (
            "SYNC" if self.is_synchronized() else "PARTIAL")
        return f"PhaseField(N={len(self.thetas)}, R={self.order:.3f}, {state})"
