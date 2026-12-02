"""Сыночек — AI-агент, учится готовить."""
import numpy as np
from .base_agent import BaseAgent


class SonAgent(BaseAgent):
    """AI-агент: учится на рецептах, оптимизирует Q."""

    def __init__(self, seed: int = 42):
        super().__init__(name="son_ai_agent", dim=8, seed=seed)
        self.skill = 0.0
        self.meals_cooked = 0

    def cook(self, state_vector: np.ndarray) -> dict:
        quality = self.predict(state_vector)
        self.meals_cooked += 1
        self.skill = min(1.0, self.skill + 0.01)
        return {"quality": quality, "skill": self.skill,
                "meals": self.meals_cooked}

    def train_episode(self, x: np.ndarray, target_quality: float) -> float:
        return self.learn(x, target_quality, lr=0.02)
