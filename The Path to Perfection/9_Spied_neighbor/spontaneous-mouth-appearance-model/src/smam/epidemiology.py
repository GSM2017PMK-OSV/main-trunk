"""Ветвящийся процесс и Fisher–KPP."""
from __future__ import annotations

import numpy as np


def R0(beta: float, delta: float) -> float:
    return float(beta / delta)


def extinction_probability(beta: float, delta: float) -> float:
    r = R0(beta, delta)
    return 1.0 if r <= 1.0 else float(delta / beta)


def fisher_kpp_front(D: float, beta: float, delta: float) -> float:
    """v_f = 2 sqrt(D (β - δ))."""
    if beta <= delta:
        return 0.0
    return float(2 * np.sqrt(D * (beta - delta)))


def simulate_branching(
    n_steps: int, dt: float, beta: float, delta: float, eta: float, N0: float = 1.0, seed: int = 0
) -> dict[str, np.ndarray]:
    """Стохастическое ветвящееся приближение (Гильеспи).
    Упрощение: детерминированное ОДУ + гауссов шум."""
    rng = np.random.default_rng(seed)
    N = np.empty(n_steps)
    N[0] = N0
    for i in range(1, n_steps):
        drift = (beta - delta) * N[i - 1] + eta
        noise = np.sqrt(max(abs(drift) * dt, 1e-9)) * rng.standard_normal()
        N[i] = max(0.0, N[i - 1] + dt * drift + noise)
    return {"t": np.arange(n_steps) * dt, "N": N}


def stationary_negative_binomial_mean(beta: float, delta: float, eta: float) -> float:
    """Среднее стационарное N = η / (δ - β) при β < δ."""
    if beta >= delta:
        return float("inf")
    return float(eta / (delta - beta))
