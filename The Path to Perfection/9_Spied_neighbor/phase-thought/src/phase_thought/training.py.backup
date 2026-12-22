"""Обучение: настройка K и шума. Отец отпускает руль."""

from __future__ import annotations
import numpy as np
from .field import PhaseField


def train_field(
    n: int = 64,
    n_steps: int = 500,
    K: float = 5.0,
    noise: float = 0.05,
    omega_mean: float = 0.0,
    omega_std: float = 0.1,
    seed: int | None = 42,
) -> dict:
    """Обучить поле: найти режим синхронизации.

    Возвращает историю порядка R(t) и финальное состояние.
    """
    fld = PhaseField.random(n, omega_mean, omega_std, K, seed)
    history = fld.run(n_steps, noise=noise, seed=seed)
    orders = history["orders"]
    return {
        "history": history,
        "final_order": float(orders[-1]),
        "mean_order": float(np.mean(orders[n_steps // 2:])),
        "field": fld,
    }


def schedule_K(
    n: int = 64,
    n_steps: int = 500,
    K_start: float = 0.1,
    K_end: float = 5.0,
    noise: float = 0.05,
    seed: int | None = 42,
) -> dict:
    """Отец отпускает руль: K растёт от K_start до K_end."""
    fld = PhaseField.random(n, 0.0, 0.1, K_start, seed)
    rng = np.random.default_rng(seed)
    orders = np.zeros(n_steps + 1)
    orders[0] = fld.order
    for t in range(n_steps):
        fld.K = K_start + (K_end - K_start) * (t / max(n_steps - 1, 1))
        fld.step(noise=noise, rng=rng)
        orders[t + 1] = fld.order
    return {
        "orders": orders,
        "field": fld,
        "K_schedule": np.linspace(K_start, K_end, n_steps),
    }


def evaluate_field(result: dict) -> dict:
    """Метрики: финальный R, средний R, коллапс, синхронизация."""
    fld = result["field"]
    orders = result["history"]["orders"]
    return {
        "final_order": float(orders[-1]),
        "mean_order": float(np.mean(orders)),
        "collapsed": fld.is_collapsed(),
        "synchronized": fld.is_synchronized(),
    }
