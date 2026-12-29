"""Контур обратной связи: симуляция реальности после действия."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Feedback:
    observed_sheep_safe: bool
    observed_contamination: float
    observed_shares: list
    noise: float = 0.0


def simulate_reality(solution, rng=None, noise_std: float = 0.02) -> Feedback:
    """
    Реальность отличается от модели: шум в долях и загрязнении.
    Это источник обучения.
    """
    rng = rng or np.random.default_rng()
    noisy_shares = np.clip(
        np.array(solution.shares) + rng.normal(0, noise_std, len(solution.shares)),
        0, 1,
    )
    noisy_shares /= noisy_shares.sum()
    c_obs = max(0.0, solution.c_after + rng.normal(0, noise_std))
    return Feedback(
        observed_sheep_safe=solution.sheep_safe and c_obs <= 1.05,
        observed_contamination=c_obs,
        observed_shares=noisy_shares.tolist(),
        noise=noise_std,
    )
