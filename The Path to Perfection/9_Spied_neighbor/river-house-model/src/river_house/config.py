from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class AgentSpec:
    name: str
    r: float          # внутренняя скорость роста
    K: float          # ёмкость
    gamma: float      # КПД усвоения
    delta: float      # метаболизм
    lam: float        # траты на избегание
    mu: float         # чувствительность страха
    nu: float         # затухание страха
    chi: float        # интенсивность шума паники
    eta: float        # рациональность выбора зоны
    w_e: float = 1.0
    w_p: float = 1.0
    w_c: float = 0.5
    w_h: float = 2.0
    home: int = 0     # индекс зоны-дома
    discount: float = 0.5  # дисконт в игре


@dataclass
class ModelConfig:
    zones: List[str] = field(default_factory=lambda: [
        "basement", "pantry", "kitchen", "veranda", "stove"
    ])
    zone_positions: List[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0, 4.0])
    sigma: float = 1.0
    agents: Dict[str, AgentSpec] = field(default_factory=dict)
    alpha: Dict[tuple, float] = field(default_factory=dict)  # (prey, predator)
    beta: Dict[tuple, float] = field(default_factory=dict)
    dt: float = 0.01
    t_end: float = 50.0
    seed: int = 42


def default_config() -> ModelConfig:
    cfg = ModelConfig()
    cfg.agents = {
        "som":   AgentSpec("som",   r=0.05, K=20, gamma=0.6, delta=0.02, lam=0.01,
                           mu=0.05, nu=0.02, chi=0.0,  eta=0.5, home=0, discount=0.95),
        "shchuka": AgentSpec("shchuka", r=0.15, K=30, gamma=0.7, delta=0.03, lam=0.02,
                             mu=0.2,  nu=0.05, chi=0.1,  eta=1.0, home=1, discount=0.8),
        "okun":  AgentSpec("okun",  r=0.25, K=40, gamma=0.7, delta=0.04, lam=0.03,
                           mu=0.3,  nu=0.08, chi=0.2,  eta=1.5, home=2, discount=0.6),
        "ukleika": AgentSpec("ukleika", r=0.6, K=200, gamma=0.6, delta=0.05, lam=0.05,
                             mu=0.5, nu=0.1, chi=0.8, eta=1.0, home=3, discount=0.3),
        "mirnye": AgentSpec("mirnye", r=0.3, K=120, gamma=0.5, delta=0.03, lam=0.02,
                            mu=0.2, nu=0.05, chi=0.1, eta=0.8, home=4, discount=0.7),
    }
    # alpha[(prey, predator)] — кто кого ест
    cfg.alpha = {
        ("ukleika", "shchuka"): 0.02,
        ("ukleika", "okun"): 0.015,
        ("ukleika", "som"): 0.005,
        ("mirnye", "shchuka"): 0.01,
        ("mirnye", "som"): 0.008,
        ("okun", "shchuka"): 0.01,
        ("okun", "som"): 0.005,
        ("shchuka", "som"): 0.004,
    }
    # beta[(eater, source)] — мусорная поддержка
    cfg.beta = {
        ("ukleika", "mirnye"): 0.002,
        ("mirnye", "mirnye"): 0.004,
        ("okun", "ukleika"): 0.001,
        ("som", "mirnye"): 0.002,
    }
    return cfg
