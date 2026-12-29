"""Многоагентная социальная динамика."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SocialAgent:
    name: str
    alpha: float = 1.0   # вес вкуса
    beta: float = 1.0    # вес сытости
    gamma: float = 2.0   # вес гигиены
    delta: float = 1.5   # вес социального
    epsilon: float = 1.0 # вес морали
    u_min: float = 0.0   # минимальная приемлемая полезность ("овца цела")


def utility(agent: SocialAgent, x_share: float, contamination: float,
            other_shares: np.ndarray, K: np.ndarray) -> float:
    """U_s = a*Vвкус + b*Vсыт - g*Rгиг - d*Rсоц - e*Rмор."""
    V_taste = x_share
    V_satiety = x_share
    R_hyg = contamination * x_share
    R_social = float(np.sum(K * (x_share > other_shares))) if len(other_shares) else 0.0
    R_moral = 0.0  # при честном делении
    return (agent.alpha * V_taste + agent.beta * V_satiety
            - agent.gamma * R_hyg - agent.delta * R_social
            - agent.epsilon * R_moral)


def fair_share(n: int) -> np.ndarray:
    """Парето-оптимум по умолчанию: x_i = 1/n."""
    if n <= 0:
        raise ValueError("n должно быть > 0")
    return np.full(n, 1.0 / n)


def check_sheep_safe(agents: list[SocialAgent], shares: np.ndarray,
                     contamination: float, K: np.ndarray) -> bool:
    """Условие 'овцы целы': U_s >= U_min для всех."""
    for i, a in enumerate(agents):
        others = np.delete(shares, i)
        K_i = K[i][np.arange(len(agents)) != i] if K.size else np.array([])
        u = utility(a, shares[i], contamination, others, K_i)
        if u < a.u_min:
            return False
    return True
