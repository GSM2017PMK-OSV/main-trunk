"""Базовый агент — нейросеть-родитель."""

import numpy as np


class BaseAgent:
    def __init__(self, name: str, dim: int = 8, seed: int = 42):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.weights = self.rng.normal(0, 0.1, dim)

    def predict(self, x: np.ndarray) -> float:
        return float(np.dot(self.weights, x))

    def learn(self, x: np.ndarray, y: float, lr: float = 0.01):
        y_hat = self.predict(x)
        err = y - y_hat
        self.weights += lr * err * x
        return abs(err)
