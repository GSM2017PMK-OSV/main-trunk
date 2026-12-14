"""Нейронная популяция Вильсона–Коуэна + условие «не успели»."""
from __future__ import annotations

import numpy as np


def phi_activation(z: np.ndarray, gain: float = 1.0, threshold: float = 0.0) -> np.ndarray:
    """Сигмоида."""
    return 1.0 / (1.0 + np.exp(-gain * (z - threshold)))


def simulate_neural(
    n_steps: int,
    dt: float,
    stimulus_fn,
    tau: float = 0.1,
    tau_I: float = 0.2,
    w: float = 1.0,
    w_I: float = 0.5,
    w_E: float = 1.0,
    E0: float = 0.1,
    I0: float = 0.1,
) -> dict[str, np.ndarray]:
    """τ Ė = -E + φ(wE - w_I I + s(t)), τ_I İ = -I + φ_I(w_E E)."""
    t = np.arange(n_steps) * dt
    E = np.empty(n_steps)
    I = np.empty(n_steps)
    E[0], I[0] = E0, I0
    for i in range(1, n_steps):
        s = stimulus_fn(t[i - 1])
        E[i] = E[i - 1] + dt / tau * (-E[i - 1] + phi_activation(w * E[i - 1] - w_I * I[i - 1] + s))
        I[i] = I[i - 1] + dt / tau_I * (-I[i - 1] + phi_activation(w_E * E[i - 1]))
    return {"t": t, "E": E, "I": I}


def recognition_time(E: np.ndarray, t: np.ndarray, threshold: float = 0.5) -> float:
    """Первое время, когда E > threshold."""
    idx = np.argmax(E > threshold)
    return float(t[idx]) if E[idx] > threshold else float("inf")


def not_in_time_condition(tau_neuro: float, tau_motor: float, tau_acoustic: float) -> bool:
    """«Не успели»: τ_нейр + τ_мотор > τ_акуст."""
    return (tau_neuro + tau_motor) > tau_acoustic
