"""Безопасность роя: лимиты, расходимость, этика."""
import numpy as np

class SwarmSafety:
    def __init__(self, max_param_abs: float = 1e3,
                 max_fitness: float = 1e6,
                 max_mutation_rate: float = 0.5):
        self.max_param_abs = max_param_abs
        self.max_fitness = max_fitness
        self.max_mutation_rate = max_mutation_rate

    def sanitize_genome(self, params: np.ndarray) -> np.ndarray:
        params = np.nan_to_num(params, nan=0.0, posinf=self.max_param_abs,
                               neginf=-self.max_param_abs)
        return np.clip(params, -self.max_param_abs, self.max_param_abs)

    def check_fitness(self, fitness: float) -> float:
        if not np.isfinite(fitness):
            return 0.0
        return float(np.clip(fitness, -self.max_fitness, self.max_fitness))

    def clamp_mutation(self, rate: float) -> float:
        return float(np.clip(rate, 0.0, self.max_mutation_rate))

    def audit(self, swarm) -> dict:
        params = np.array([a.genome.params for a in swarm.agents])
        return {
            "finite": bool(np.all(np.isfinite(params))),
            "max_abs": float(np.max(np.abs(params))),
            "mutation_rate_ok": swarm.mutation_rate <= self.max_mutation_rate,
        }
