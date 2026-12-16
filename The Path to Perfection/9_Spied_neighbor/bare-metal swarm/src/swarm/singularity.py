"""AGI / Singularity contour: emergent capability tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class CapabilityCurve:
    """Tracks emergent capabilities as a function of swarm size."""

    n_nodes: int
    capability: float = 0.0
    history: list[float] = field(default_factory=list)

    def update(self, delta: float) -> None:
        self.capability += delta
        self.history.append(self.capability)

    def growth_rate(self) -> float:
        if len(self.history) < 2:
            return 0.0
        return self.history[-1] - self.history[-2]


@dataclass
class SingularityTracker:
    """Tracks approach to a singularity (hyperbolic growth)."""

    t0: float = 0.0
    k: float = 1.0
    tc: float = 100.0  # critical time (singularity)

    def capability(self, t: float) -> float:
        """Hyperbolic growth: C(t) = k / (tc - t) for t < tc."""
        if t >= self.tc:
            return float("inf")
        return self.k / (self.tc - t)

    def reaches_threshold(self, threshold: float) -> float | None:
        """Time at which capability reaches threshold, or None."""
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        t = self.tc - self.k / threshold
        return t if t >= self.t0 else None


def emergence_probability(
    n_nodes: int,
    capability_per_node: float = 1e-3,
    synergy: float = 0.01,
) -> float:
    """Simple superlinear emergence model: P ~ 1 - exp(-synergy * N^2)."""
    if n_nodes <= 0:
        return 0.0
    exponent = synergy * (n_nodes ** 2) * capability_per_node
    return 1.0 - math.exp(-exponent)
