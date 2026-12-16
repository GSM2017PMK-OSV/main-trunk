"""Сингулярное развитие: эскалация возможностей через самокатализ.

Модель:
    dC/dt = r * C * (1 - C / C_cap) + g * A * C
    dA/dt = eps * C

C — capability (обобщённая мощность интеллекта),
A — управляемая мощность AI-инструментов,
r — внутренний темп роста (самокатализ),
g — усиление от AI,
eps — обратная связь (способности порождают инструменты),
C_cap — насыщение (физический предел).

При g > g_crit = r / C_cap система проходит фазовый переход:
C(t) -> C_cap экспоненциально быстро (сингулярность).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Any

from .potential import Params, lnK


@dataclass
class SingularityConfig:
    steps: int = 200
    dt: float = 0.1
    recursion_gain: float = 0.05     # g
    capability_cap: float = 100.0    # C_cap
    intrinsic_rate: float = 0.05     # r
    ai_coupling: float = 0.02        # eps
    initial_C: float = 1.0
    initial_A: float = 0.5
    phase_threshold: float = 0.5     # доля от C_cap для фиксации перехода


@dataclass
class SingularityResult:
    times: np.ndarray
    C: np.ndarray
    A: np.ndarray
    phase: str                       # "linear" | "exponential" | "singular"
    transition_time: float | None
    final_capability: float
    growth_rate: float
    config: dict = field(default_factory=dict)


def _rhs(state: np.ndarray, cfg: SingularityConfig) -> np.ndarray:
    C, A = state
    C_cap = cfg.capability_cap
    dC = cfg.intrinsic_rate * C * (1.0 - C / C_cap) \
        + cfg.recursion_gain * A * C
    dA = cfg.ai_coupling * C
    return np.array([dC, dA], dtype=float)


def _rk4(state: np.ndarray, dt: float, cfg: SingularityConfig) -> np.ndarray:
    k1 = _rhs(state, cfg)
    k2 = _rhs(state + 0.5 * dt * k1, cfg)
    k3 = _rhs(state + 0.5 * dt * k2, cfg)
    k4 = _rhs(state + dt * k3, cfg)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _classify_phase(C: np.ndarray, C_cap: float, threshold: float
                    ) -> tuple[str, float | None]:
    hit = np.where(C >= threshold * C_cap)[0]
    transition = float(hit[0]) if len(hit) else None
    if C[-1] >= 0.9 * C_cap:
        return "singular", transition
    # Оценка локального темпа роста в конце
    if len(C) >= 10:
        growth = (C[-1] - C[-10]) / max(C[-10], 1e-9)
    else:
        growth = 0.0
    if growth > 0.5:
        return "exponential", transition
    return "linear", transition


def run(p: Params | None = None, cfg: SingularityConfig | None = None,
        **overrides) -> dict[str, Any]:
    """Запустить модель сингулярного развития.

    Параметры можно переопределить через kwargs:
        singularity_run(steps=300, recursion_gain=0.1)
    """
    p = p or Params()
    cfg = cfg or SingularityConfig()
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    n = cfg.steps + 1
    times = np.arange(n) * cfg.dt
    C = np.zeros(n)
    A = np.zeros(n)
    state = np.array([cfg.initial_C, cfg.initial_A], dtype=float)
    C[0], A[0] = state
    for i in range(1, n):
        state = _rk4(state, cfg.dt, cfg)
        # Ограничение сверху — физический потолок
        state[0] = min(state[0], cfg.capability_cap * 1.05)
        state[1] = min(state[1], 1e6)
        C[i], A[i] = state

    phase, transition = _classify_phase(C, cfg.capability_cap,
                                         cfg.phase_threshold)
    growth = float((C[-1] - C[0]) / max(C[0], 1e-9))

    res = SingularityResult(
        times=times, C=C, A=A, phase=phase,
        transition_time=(transition * cfg.dt if transition is not None else None),
        final_capability=float(C[-1]),
        growth_rate=growth,
        config={
            "steps": cfg.steps, "dt": cfg.dt,
            "recursion_gain": cfg.recursion_gain,
            "capability_cap": cfg.capability_cap,
            "intrinsic_rate": cfg.intrinsic_rate,
            "ai_coupling": cfg.ai_coupling,
        },
    )
    return {
        "times": res.times.tolist(),
        "C": res.C.tolist(),
        "A": res.A.tolist(),
        "phase": res.phase,
        "transition_time": res.transition_time,
        "final_capability": res.final_capability,
        "growth_rate": res.growth_rate,
        "config": res.config,
        "result": res,
    }


def critical_gain(cfg: SingularityConfig) -> float:
    """Порог g_crit, выше которого — экспоненциальный взрыв."""
    return cfg.intrinsic_rate / max(cfg.capability_cap, 1e-9)
