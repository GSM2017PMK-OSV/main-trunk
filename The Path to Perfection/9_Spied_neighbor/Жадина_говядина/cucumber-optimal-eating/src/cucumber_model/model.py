"""Единая сборка модели."""
from dataclasses import dataclass, field
import numpy as np
from .physics import mass_balance, energy_transfer, entropy_production, contamination_dynamics
from .social import SocialAgent, check_sheep_safe
from .optimizer import optimize


@dataclass
class ModelParams:
    m0: float = 0.15          # масса огурца, кг
    q_o: float = 15000.0      # калорийность, Дж/кг (условно)
    eta: float = 0.85         # КПД
    c0: float = 10.0          # начальное загрязнение
    c_dop: float = 1.0        # допустимое
    k_deg: float = 0.5        # скорость деградации
    T: float = 300.0          # температура, К
    sigma: float = 0.01       # внутренняя энтропия
    n_agents: int = 2         # волк + овца


@dataclass
class Solution:
    shares: np.ndarray
    t_wash: float
    c_after: float
    mass_remaining: float
    energy_total: float
    entropy_total: float
    sheep_safe: bool
    objective: float


class CucumberModel:
    def __init__(self, params: ModelParams = ModelParams(),
                 agents: list[SocialAgent] | None = None):
        self.params = params
        self.agents = agents or [SocialAgent("wolf"), SocialAgent("sheep")]
        self.K = np.zeros((len(self.agents), len(self.agents)))

    def solve(self) -> Solution:
        p = self.params
        res = optimize(p.n_agents, p.c0, p.c_dop, p.k_deg)
        eaten = p.m0 * (1 - 1e-6)
        remaining = mass_balance(p.m0, eaten, 0.0)
        energy = energy_transfer(eaten, p.q_o, p.eta)
        entropy = entropy_production(energy * (1 - p.eta), p.T, p.sigma)
        safe = check_sheep_safe(self.agents, res.shares, res.contamination_after, self.K)
        return Solution(
            shares=res.shares,
            t_wash=res.t_wash,
            c_after=res.contamination_after,
            mass_remaining=remaining,
            energy_total=energy,
            entropy_total=entropy,
            sheep_safe=safe,
            objective=res.objective,
        )
