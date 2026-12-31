"""High-level orchestrator combining all submodels."""

from __future__ import annotations

import numpy as np

from .config import ModelConfig
from .dynamics import simulate_head
from .saliva import simulate_saliva
from .synchronization import simulate_kuramoto
from .control import simulate_leader_follower
from .quality import quality_functional


def run_full_simulation(cfg: ModelConfig | None = None) -> dict:
    cfg = cfg or ModelConfig()

    head = simulate_head(cfg)
    saliva = simulate_saliva(cfg)
    sync = simulate_kuramoto(cfg)
    control = simulate_leader_follower(cfg)

    n = min(len(head["t"]), len(sync["t"]), len(saliva["t"]))
    ds_dt = np.gradient(saliva["s"][:n], cfg.dt)
    q = quality_functional(
        theta_dot=head["omega"][:n],
        phase_diff=sync["phase_diff"][:n],
        ds_dt=ds_dt,
        dt=cfg.dt,
    )

    return {
        "config": cfg,
        "head": head,
        "saliva": saliva,
        "sync": sync,
        "control": control,
        "quality": q,
    }
