from __future__ import annotations
import numpy as np
from .config import ModelConfig, default_config, AgentSpec
from .state import State
from .core import derivatives
from .newcomer import NewcomerSpec, niche_index


def numerical_jacobian(cfg: ModelConfig, state: State, eps: float = 1e-4) -> np.ndarray:
    """Якобиан детерминированного ядра по (n, e, p)."""
    k = len(state.names)
    dim = 3 * k
    J = np.zeros((dim, dim))

    def pack(s: State) -> np.ndarray:
        return np.concatenate([s.n, s.e, s.p])

    def unpack(x: np.ndarray) -> State:
        s = state.copy()
        s.n = x[:k].copy()
        s.e = x[k:2*k].copy()
        s.p = x[2*k:].copy()
        return s

    x0 = pack(state)
    f0 = _f(cfg, state)
    for j in range(dim):
        x = x0.copy()
        x[j] += eps
        s = unpack(x)
        f = _f(cfg, s)
        J[:, j] = (f - f0) / eps
    return J


def _f(cfg: ModelConfig, state: State) -> np.ndarray:
    dn, de, dp = derivatives(cfg, state)
    return np.concatenate([dn, de, dp])


def max_real_eigenvalue(J: np.ndarray) -> float:
    eig = np.linalg.eigvals(J)
    return float(np.max(np.real(eig)))


def bifurcation_scan(cfg: ModelConfig | None = None,
                     param_name: str = "alpha_to_ukleika",
                     values: np.ndarray | None = None) -> dict:
    """Скан λ_max по параметру новичка (сила хищничества на уклейку)."""
    cfg = cfg or default_config()
    values = values if values is not None else np.linspace(0.0, 0.1, 21)

    names = list(cfg.agents.keys())
    base = State.zeros(names)
    for i, name in enumerate(names):
        base.h[i] = cfg.agents[name].home
        base.n[i] = cfg.agents[name].K * 0.5
        base.e[i] = 0.5
        base.p[i] = 0.3

    lambdas = []
    for a in values:
        s = base.copy()
        J = numerical_jacobian(cfg, s)
        # возмущение: новичок давит уклейку — добавляем в строку уклейки
        i_u = names.index("ukleika")
        J[i_u, i_u] -= a * 1.0  # упрощённая поправка
        lambdas.append(max_real_eigenvalue(J))

    return {"param": param_name, "values": values, "lambda_max": np.array(lambdas)}


def sensitivity(cfg: ModelConfig | None = None,
                state: State | None = None) -> dict:
    """Чувствительность λ_max к параметрам агентов (конечные разности)."""
    cfg = cfg or default_config()
    if state is None:
        names = list(cfg.agents.keys())
        state = State.zeros(names)
        for i, name in enumerate(names):
            state.h[i] = cfg.agents[name].home
            state.n[i] = cfg.agents[name].K * 0.5
            state.e[i] = 0.5
            state.p[i] = 0.3

    J0 = numerical_jacobian(cfg, state)
    lam0 = max_real_eigenvalue(J0)
    out = {}
    for name, spec in cfg.agents.items():
        for field_name in ("r", "K", "gamma", "delta", "mu", "nu", "chi"):
            old = getattr(spec, field_name)
            eps = max(abs(old), 1e-3) * 1e-3
            setattr(spec, field_name, old + eps)
            lam = max_real_eigenvalue(numerical_jacobian(cfg, state))
            setattr(spec, field_name, old)
            out[(name, field_name)] = (lam - lam0) / eps
    return {"lambda_max": lam0, "derivatives": out}
