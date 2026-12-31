from __future__ import annotations
import numpy as np
from .config import ModelConfig, default_config
from .state import State
from .core import derivatives
from .stochastic import stochastic_step
from .zones import choose_zones
from .game import update_strategies
from .hierarchy import order
from .newcomer import NewcomerSpec, predict_newcomer


def simulate(cfg: ModelConfig | None = None, steps: int | None = None) -> dict:
    cfg = cfg or default_config()
    rng = np.random.default_rng(cfg.seed)
    np.random.seed(cfg.seed)

    names = list(cfg.agents.keys())
    state = State.zeros(names)
    for i, name in enumerate(names):
        state.h[i] = cfg.agents[name].home

    steps = steps or int(cfg.t_end / cfg.dt)
    hist = {"t": [], "n": [], "e": [], "p": [], "h": []}

    for step in range(steps):
        choose_zones(cfg, state)
        update_strategies(cfg, state)
        dn, de, dp = derivatives(cfg, state)
        dp_noise = stochastic_step(cfg, state, rng, cfg.dt)

        state.n = np.clip(state.n + cfg.dt * dn, 1e-3, None)
        state.e = np.clip(state.e + cfg.dt * de, 0.0, 1.0)
        state.p = np.clip(state.p + cfg.dt * dp + dp_noise, 0.0, 1.0)

        if step % max(1, steps // 200) == 0:
            hist["t"].append(step * cfg.dt)
            hist["n"].append(state.n.copy())
            hist["e"].append(state.e.copy())
            hist["p"].append(state.p.copy())
            hist["h"].append(state.h.copy())

    return {"config": cfg, "final_state": state, "history": hist, "order": order(state)}


def simulate_with_newcomer(cfg: ModelConfig | None, nc: NewcomerSpec) -> dict:
    cfg = cfg or default_config()
    base = simulate(cfg)
    prediction = predict_newcomer(cfg, base["final_state"], nc)
    return {"base": base, "prediction": prediction}
