"""Fitness, eviction, auction."""

from __future__ import annotations

import numpy as np

from .model import Node, SwarmConfig


def fitness(node: Node, cfg: SwarmConfig) -> float:
    """Node fitness: throughput - temperature - errors + reputation."""
    return (
        cfg.alpha * node.tokens_per_sec
        - cfg.beta * max(0.0, node.temp_c - cfg.temp_crit_c)
        - cfg.gamma * node.errors
        + cfg.delta * node.reputation
    )


def eviction_mask(nodes: list[Node], cfg: SwarmConfig) -> list[bool]:
    """Return True for nodes that should be evicted (fitness below threshold)."""
    mask = []
    for n in nodes:
        hist = n.fitness_history[-cfg.evict_window:]
        if len(hist) < cfg.evict_window:
            mask.append(False)
            continue
        mask.append(float(np.mean(hist)) < cfg.evict_threshold)
    return mask


def auction(
    bids: list[tuple[int, float]],
    reserve_price: float = 0.0,
) -> tuple[int | None, float]:
    """Second-price (Vickrey) auction.

    bids: list of (node_id, bid_value)
    Returns (winner_id, price_paid) or (None, 0.0) if no valid bid.
    """
    valid = [(i, b) for i, b in bids if b > reserve_price]
    if not valid:
        return None, 0.0
    valid.sort(key=lambda x: x[1], reverse=True)
    winner = valid[0][0]
    price = valid[1][1] if len(valid) > 1 else reserve_price
    return winner, price
