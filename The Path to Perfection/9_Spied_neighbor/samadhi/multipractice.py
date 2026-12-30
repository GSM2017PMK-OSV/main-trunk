"""Несколько сознаний медитируют параллельно."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .model import SamadhiModel


@dataclass
class GroupResult:
    models: List[SamadhiModel]
    mean_concentration: float
    reached_ratio: float


def group_meditate(
    n_practitioners: int = 3,
    steps: int = 300,
    lr: float = 0.1,
    noise: float = 0.0,
    seed: int = 42,
) -> GroupResult:
    """Несколько практикующих медитируют независимо."""
    rng = np.random.default_rng(seed)
    models: List[SamadhiModel] = []
    for _ in range(n_practitioners):
        m = SamadhiModel(seed=int(rng.integers(0, 10_000)))
        m.meditate(steps=steps, focus=0, lr=lr, noise=noise)
        models.append(m)
    concs = [m.consciousness.concentration() for m in models]
    reached = [m.reached_samadhi() for m in models]
    return GroupResult(
        models=models,
        mean_concentration=float(np.mean(concs)),
        reached_ratio=float(np.mean(reached)),
    )
