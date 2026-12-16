"""BFT quorum and compromise probability."""

from __future__ import annotations

import math


def bft_quorum(n_nodes: int) -> int:
    """Byzantine fault-tolerant quorum: floor(2N/3) + 1."""
    return (2 * n_nodes) // 3 + 1


def compromise_probability(n_nodes: int, p_compromise: float) -> float:
    """Probability that >= N/3 nodes are compromised (binomial tail)."""
    if not (0.0 <= p_compromise <= 1.0):
        raise ValueError("p_compromise must be in [0, 1]")
    threshold = math.ceil(n_nodes / 3)
    if p_compromise == 0.0:
        return 0.0
    if p_compromise == 1.0:
        return 1.0
    # Sum of binomial tail
    total = 0.0
    for k in range(threshold, n_nodes + 1):
        total += math.comb(n_nodes, k) * (p_compromise ** k) * ((1 - p_compromise) ** (n_nodes - k))
    return total


def chernoff_bound(n_nodes: int, p_compromise: float) -> float:
    """Chernoff-style upper bound for the binomial tail."""
    if p_compromise >= 1.0 / 3.0:
        return 1.0
    if p_compromise <= 0.0:
        return 0.0
    # D_KL(1/3 || p)
    q = 1.0 / 3.0
    d = q * math.log(q / p_compromise) + (1 - q) * math.log((1 - q) / (1 - p_compromise))
    return math.exp(-n_nodes * d)
