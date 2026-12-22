from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

class AgentRole(str, Enum):
    THEORIST = "theorist"       # выдвигает уравнения/гипотезы
    SIMULATOR = "simulator"     # запускает модель
    CRITIC = "critic"           # проверяет ограничения
    EXPLORER = "explorer"       # исследует пространство параметров
    INTEGRATOR = "integrator"   # объединяет результаты

@dataclass
class Genome:
    """Вектор параметров агента (гены)."""
    params: np.ndarray
    fitness: float = 0.0
    age: int = 0

    def mutate(self, rate: float, rng: np.random.Generator) -> "Genome":
        mask = rng.random(self.params.shape) < rate
        noise = rng.normal(0, 0.1, size=self.params.shape)
        new_params = self.params + mask * noise
        return Genome(params=new_params, fitness=0.0, age=self.age + 1)

    def crossover(self, other: "Genome", rng: np.random.Generator) -> "Genome":
        mask = rng.random(self.params.shape) < 0.5
        child = np.where(mask, self.params, other.params)
        return Genome(params=child, fitness=0.0, age=0)

@dataclass
class Memory:
    capacity: int = 1000
    decay: float = 0.99
    items: List[Dict[str, Any]] = field(default_factory=list)

    def push(self, item: Dict[str, Any]) -> None:
        self.items.append(item)
        if len(self.items) > self.capacity:
            self.items.pop(0)
        # затухание значимости
        for it in self.items:
            it["weight"] = it.get("weight", 1.0) * self.decay

    def sample(self, k: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
        if not self.items:
            return []
        weights = np.array([it.get("weight", 1.0) for it in self.items])
        weights = weights / weights.sum()
        idx = rng.choice(len(self.items), size=min(k, len(self.items)),
                         replace=False, p=weights)
        return [self.items[i] for i in idx]

class Agent:
    def __init__(self, role: AgentRole, genome: Genome,
                 memory: Memory | None = None, rng: np.random.Generator | None = None):
        self.role = role
        self.genome = genome
        self.memory = memory or Memory()
        self.rng = rng or np.random.default_rng()
        self.history: List[float] = []

    def act(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Действие агента зависит от роли."""
        p = self.genome.params
        if self.role == AgentRole.THEORIST:
            return {"type": "hypothesis", "params": p.tolist(),
                    "note": "propose new term"}
        if self.role == AgentRole.SIMULATOR:
            return {"type": "simulation", "params": p.tolist(),
                    "result": float(np.sum(p**2))}
        if self.role == AgentRole.CRITIC:
            ok = bool(np.all(np.isfinite(p)) and np.all(np.abs(p) < 1e3))
            return {"type": "critique", "valid": ok}
        if self.role == AgentRole.EXPLORER:
            return {"type": "explore", "sample": (p + self.rng.normal(0, 0.05, p.shape)).tolist()}
        if self.role == AgentRole.INTEGRATOR:
            return {"type": "integrate", "summary": float(np.mean(p))}
        return {"type": "noop"}

    def update(self, reward: float) -> None:
        self.genome.fitness = reward
        self.history.append(reward)
        self.memory.push({"role": self.role.value, "reward": reward,
                          "params": self.genome.params.tolist(), "weight": 1.0})
