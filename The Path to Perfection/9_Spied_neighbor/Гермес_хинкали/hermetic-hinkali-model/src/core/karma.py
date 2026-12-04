"""Карма и реинкарнация как обучение с памятью."""

import numpy as np


class KarmaEngine:
    """Итеративная динамика с обучением."""

    def __init__(self, eta: float = 0.01, gamma: float = 0.95, n_lives: int = 50):
        self.eta = eta
        self.gamma = gamma
        self.n_lives = n_lives
        self.history = []

    def loss(self, theta: np.ndarray, target: np.ndarray) -> float:
        """L = ||theta - target||^2."""
        return float(np.sum((theta - target) ** 2))

    def gradient(self, theta: np.ndarray, target: np.ndarray) -> np.ndarray:
        return 2.0 * (theta - target)

    def value_function(self, rewards: list) -> float:
        """V(s) = E[sum gamma^t r_t]."""
        return float(sum(self.gamma**t * r for t, r in enumerate(rewards)))

    def train(self, theta0: np.ndarray, target: np.ndarray):
        """theta_{n+1} = theta_n - eta * grad L."""
        theta = np.array(theta0, dtype=float)
        for life in range(self.n_lives):
            L = self.loss(theta, target)
            self.history.append({"life": life, "loss": L, "theta": theta.copy()})
            if L < 1e-6:
                break
            theta -= self.eta * self.gradient(theta, target)
        return theta, self.history
