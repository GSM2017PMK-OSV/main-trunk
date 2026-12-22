"""Самосовершенствующаяся AGI-петля (self-improvement loop).

Агент имеет политику π: наблюдение -> управление.
На каждом поколении:
    1. Мутации политики (возмущение параметров).
    2. Оценка через модель CME (J(u), health, capability).
    3. Отбор элиты.
    4. Обновление «мета-параметров» — агент учится лучше управлять.

Это дискретная версия сингулярного развития:
    capability_{k+1} = capability_k + alpha * improvement_k
    improvement_k = max_{pi in mutations} score(pi)
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any
import numpy as np

from .potential import Params, lnK
from .model import State, simulate, const_control
from .analysis import equilibrium, health_conditions
from .optimizer import OptimizerConfig
from .singularity import SingularityConfig, critical_gain


@dataclass
class SelfImproveConfig:
    generations: int = 20
    population: int = 6
    mutation_rate: float = 0.15
    elite_frac: float = 0.3
    horizon: float = 5.0
    dt: float = 0.05
    capability_cap: float = 100.0
    initial_capability: float = 1.0
    seed: int = 42


@dataclass
class Policy:
    """Линейная политика: u = clip(w @ obs_features + b)."""
    w: np.ndarray            # (4, d_features)
    b: np.ndarray            # (4,)
    capability: float = 1.0

    def act(self, features: np.ndarray) -> tuple[float, float, float, float]:
        raw = self.w @ features + self.b
        A = float(np.exp(np.clip(raw[0], -3, 3)))
        L = float(1.0 / (1.0 + np.exp(-np.clip(raw[1], -5, 5))))
        Ad = float(np.exp(np.clip(raw[2], -3, 3)))
        Ar = float(np.exp(np.clip(raw[3], -3, 3)))
        return A, L, Ad, Ar

    def mutate(self, rate: float, rng: np.random.Generator) -> "Policy":
        return Policy(
            w=self.w + rng.normal(0, rate, size=self.w.shape),
            b=self.b + rng.normal(0, rate, size=self.b.shape),
            capability=self.capability,
        )


@dataclass
class SelfImproveResult:
    generations: int
    capability_history: list[float]
    best_J_history: list[float]
    health_ok_history: list[bool]
    final_policy: dict
    singularity_phase: str
    config: dict = field(default_factory=dict)


def _features(state: State, A: float, L: float, Ad: float, Ar: float,
              p: Params) -> np.ndarray:
    eq = equilibrium(A, L, Ad, Ar, p)
    return np.array([
        state.F, state.U, state.V, state.H, state.S,
        eq["V"], eq["H"], eq["S"],
        np.log1p(A), L, np.log1p(Ad), np.log1p(Ar),
    ], dtype=float)


def _score_policy(policy: Policy, x0: np.ndarray, p: Params,
                  cfg: SelfImproveConfig) -> tuple[float, bool]:
    feats = np.array([x0[0], x0[1], x0[2], x0[3], x0[4],
                      0.6, 0.5 * lnK(p), 0.1,
                      0.0, 1.0, 0.0, 0.0])
    u = policy.act(feats)
    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    eq = equilibrium(A, L, Ad, Ar, p)
    target = np.array([eq["F"], eq["U"], eq["V"], eq["H"], eq["S"]])
    j = float(np.sum((xs[-1] - target) ** 2))
    flags = health_conditions(A, L, Ad, Ar, p)
    ok = all(flags.values())
    if not ok:
        j += 100.0
    # Капабилити: рост, если J мал
    improvement = 1.0 / (1.0 + j)
    return j, ok, improvement


def run(p: Params | None = None, cfg: SelfImproveConfig | None = None,
        **overrides) -> dict[str, Any]:
    p = p or Params()
    cfg = cfg or SelfImproveConfig()
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    rng = np.random.default_rng(cfg.seed)
    x0 = np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2], dtype=float)

    # Инициализация политик
    d_features = 12
    population = [
        Policy(
            w=rng.normal(0, 0.1, size=(4, d_features)),
            b=np.array([0.0, 0.5, 0.0, 0.0]),
            capability=cfg.initial_capability,
        )
        for _ in range(cfg.population)
    ]

    cap_history: list[float] = []
    best_J_history: list[float] = []
    health_ok_history: list[bool] = []

    for gen in range(cfg.generations):
        scored = []
        for pol in population:
            j, ok, improvement = _score_policy(pol, x0, p, cfg)
            scored.append((j, ok, improvement, pol))
        scored.sort(key=lambda x: x[0])

        best_j, best_ok, best_improvement, best_pol = scored[0]
        cap = min(cfg.capability_cap,
                  (cap_history[-1] if cap_history else cfg.initial_capability)
                  * (1.0 + 0.2 * best_improvement))
        cap_history.append(cap)
        best_J_history.append(float(best_j))
        health_ok_history.append(bool(best_ok))

        # Отбор элиты
        elite_n = max(1, int(len(scored) * cfg.elite_frac))
        elites = [s[3] for s in scored[:elite_n]]
        new_population: list[Policy] = []
        for e in elites:
            e.capability = cap
            new_population.append(e)
        while len(new_population) < cfg.population:
            parent = elites[rng.integers(len(elites))]
            child = parent.mutate(cfg.mutation_rate, rng)
            child.capability = cap
            new_population.append(child)
        population = new_population

    # Классификация фазового перехода
    cap_arr = np.array(cap_history)
    if cap_arr[-1] >= 0.9 * cfg.capability_cap:
        phase = "singular"
    elif (cap_arr[-1] / max(cap_arr[0], 1e-9)) > 3.0:
        phase = "exponential"
    else:
        phase = "linear"

    best_pol = population[0]
    return {
        "generations": cfg.generations,
        "capability_history": cap_history,
        "best_J_history": best_J_history,
        "health_ok_history": health_ok_history,
        "final_policy": {"w": best_pol.w.tolist(),
                         "b": best_pol.b.tolist(),
                         "capability": best_pol.capability},
        "singularity_phase": phase,
        "config": asdict(cfg),
        "result": SelfImproveResult(
            generations=cfg.generations,
            capability_history=cap_history,
            best_J_history=best_J_history,
            health_ok_history=health_ok_history,
            final_policy={"w": best_pol.w.tolist(),
                          "b": best_pol.b.tolist()},
            singularity_phase=phase,
            config=asdict(cfg),
        ),
    }
