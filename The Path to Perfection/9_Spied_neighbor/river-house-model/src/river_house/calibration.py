from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.optimize import least_squares
from .config import ModelConfig, AgentSpec, default_config
from .state import State
from .core import derivatives
from .zones import choose_zones
from .game import update_strategies


@dataclass
class CalibrationResult:
    params: dict[str, float]
    cost: float
    success: bool
    message: str


def _simulate_fixed(cfg: ModelConfig, steps: int, seed: int = 0) -> np.ndarray:
    """Детерминированный прогон (без шума) для калибровки."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    names = list(cfg.agents.keys())
    state = State.zeros(names)
    for i, name in enumerate(names):
        state.h[i] = cfg.agents[name].home

    traj = []
    for _ in range(steps):
        choose_zones(cfg, state)
        update_strategies(cfg, state)
        dn, de, dp = derivatives(cfg, state)
        state.n = np.clip(state.n + cfg.dt * dn, 1e-3, None)
        state.e = np.clip(state.e + cfg.dt * de, 0.0, 1.0)
        state.p = np.clip(state.p + cfg.dt * dp, 0.0, 1.0)
        traj.append(state.n.copy())
    return np.array(traj)


def _apply_params(cfg: ModelConfig, params: np.ndarray, keys: list[tuple[str, str]]) -> None:
    for (agent, field), value in zip(keys, params):
        setattr(cfg.agents[agent], field, float(max(value, 1e-6)))


def calibrate(
    observed: np.ndarray,
    cfg: ModelConfig | None = None,
    keys: list[tuple[str, str]] | None = None,
    steps: int | None = None,
    seed: int = 0,
    max_nfev: int = 200,
) -> CalibrationResult:
    """
    Калибровка параметров θ под наблюдаемую траекторию биомасс.
    observed: shape (T, k) — наблюдения n_i(t).
    keys: список (agent, field) для калибровки.
    """
    cfg = cfg or default_config()
    steps = steps or observed.shape[0]
    keys = keys or [("ukleika", "r"), ("shchuka", "r"), ("okun", "r")]

    x0 = np.array([getattr(cfg.agents[a], f) for a, f in keys], dtype=float)

    def residual(x: np.ndarray) -> np.ndarray:
        _apply_params(cfg, x, keys)
        sim = _simulate_fixed(cfg, steps, seed=seed)
        m = min(len(sim), len(observed))
        return (sim[:m] - observed[:m]).ravel()

    res = least_squares(residual, x0, max_nfev=max_nfev, method="trf")
    _apply_params(cfg, res.x, keys)
    return CalibrationResult(
        params={f"{a}.{f}": float(v) for (a, f), v in zip(keys, res.x)},
        cost=float(res.cost),
        success=bool(res.success),
        message=res.message,
    )


def synthetic_observations(cfg: ModelConfig, steps: int = 100, seed: int = 0,
                           noise: float = 0.0) -> np.ndarray:
    """Генерация «наблюдений» из известной модели (+ шум)."""
    traj = _simulate_fixed(cfg, steps, seed=seed)
    if noise > 0:
        rng = np.random.default_rng(seed + 1)
        traj = traj + rng.normal(0.0, noise, size=traj.shape)
        traj = np.clip(traj, 1e-3, None)
    return traj
