from __future__ import annotations
import numpy as np
from typing import Any, Dict, List
from .agent import Agent, AgentRole, Genome, Memory

class Swarm:
    def __init__(self, n_agents: int = 12, dim: int = 6,
                 roles: List[str] | None = None,
                 mutation_rate: float = 0.15,
                 crossover_rate: float = 0.3,
                 elite_fraction: float = 0.2,
                 seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.memory = Memory()
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_fraction = elite_fraction
        role_list = [AgentRole(r) for r in (roles or [r.value for r in AgentRole])]
        self.agents: List[Agent] = []
        for i in range(n_agents):
            role = role_list[i % len(role_list)]
            genome = Genome(params=self.rng.normal(0, 1, size=dim))
            self.agents.append(Agent(role, genome, memory=self.memory, rng=self.rng))
        self.generation = 0
        self.best_fitness_history: List[float] = []

    def step(self, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        context = context or {}
        actions = [a.act(context) for a in self.agents]
        rewards = [self._evaluate(a, act) for a, act in zip(self.agents, actions)]
        for a, r in zip(self.agents, rewards):
            a.update(r)
        self._evolve()
        self.generation += 1
        best = max(rewards) if rewards else 0.0
        self.best_fitness_history.append(best)
        return {"generation": self.generation, "best": best,
                "mean": float(np.mean(rewards)), "actions": actions}

    def _evaluate(self, agent: Agent, action: Dict[str, Any]) -> float:
        """Фитнес: комбинация правдоподобия и новизны."""
        p = agent.genome.params
        base = -float(np.sum(p**2))  # штраф за большие параметры
        novelty = float(np.std(p))
        role_bonus = 0.1 if agent.role == AgentRole.CRITIC else 0.0
        return base + 0.5 * novelty + role_bonus

    def _evolve(self) -> None:
        self.agents.sort(key=lambda a: a.genome.fitness, reverse=True)
        n_elite = max(1, int(self.elite_fraction * len(self.agents)))
        elites = self.agents[:n_elite]
        new_agents: List[Agent] = elites.copy()
        while len(new_agents) < len(self.agents):
            parent1 = self.rng.choice(elites)
            parent2 = self.rng.choice(elites)
            if self.rng.random() < self.crossover_rate:
                child_genome = parent1.genome.crossover(parent2.genome, self.rng)
            else:
                child_genome = parent1.genome.mutate(self.mutation_rate, self.rng)
            role = self.rng.choice([a.role for a in elites])
            new_agents.append(Agent(role, child_genome, memory=self.memory, rng=self.rng))
        self.agents = new_agents
