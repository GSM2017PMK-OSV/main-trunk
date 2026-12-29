"""Детектор дрейфа среды (изменение параметров)."""
from collections import deque
import numpy as np


class DriftDetector:
    def __init__(self, window: int = 20, threshold: float = 0.15):
        self.window = window
        self.threshold = threshold
        self.history = deque(maxlen=2 * window)

    def update(self, value: float) -> bool:
        self.history.append(value)
        if len(self.history) < 2 * self.window:
            return False
        arr = np.array(self.history)
        old, new = arr[:self.window], arr[self.window:]
        drift = abs(new.mean() - old.mean()) / (abs(old.mean()) + 1e-9)
        return drift > self.threshold
