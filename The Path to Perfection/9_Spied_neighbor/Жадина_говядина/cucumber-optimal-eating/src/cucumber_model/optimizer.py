"""Вариационный принцип + множители Лагранжа."""
from dataclasses import dataclass
import numpy as np
from .physics import washing_time, contamination_dynamics


@dataclass
class OptimizerResult:
    shares: np.ndarray
    t_wash: float
    contamination_after: float
    objective: float


def optimize(n_agents: int, c0: float, c_dop: float, k_deg: float,
             alpha_sum: float = 1.0, gamma_mean: float = 2.0) -> OptimizerResult:
    """
    Минимизируем риск при максимуме полезности:
    L = alpha * sum(x_i) - gamma * c(t) * sum(x_i),  sum(x_i)=1.
    Аналитическое решение: x_i = 1/n, t* из условия c(t*) = c_dop.
    """
    t_wash = washing_time(c0, c_dop, k_deg)
    c_after = contamination_dynamics(c0, k_deg, t_wash)
    shares = np.full(n_agents, 1.0 / n_agents)
    objective = alpha_sum * shares.sum() - gamma_mean * c_after * shares.sum()
    return OptimizerResult(shares, t_wash, c_after, objective)
