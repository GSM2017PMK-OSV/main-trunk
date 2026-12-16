import numpy as np
import pytest

from swarm.model import Swarm, SwarmConfig


def test_swarm_create():
    cfg = SwarmConfig(n_nodes=10)
    s = Swarm.create(cfg)
    assert len(s.nodes) == 10
    assert all(n.alive for n in s.nodes)


def test_step_updates_generation():
    cfg = SwarmConfig(n_nodes=5)
    s = Swarm.create(cfg)
    s.step()
    assert s.generation == 1


def test_total_throughput_positive():
    cfg = SwarmConfig(n_nodes=5)
    s = Swarm.create(cfg)
    s.step(rng=np.random.default_rng(0))
    assert s.total_throughput() >= 0.0


def test_memory_bound_tps_reasonable():
    cfg = SwarmConfig()
    s = Swarm.create(cfg)
    tps = s.nodes[0].memory_bound_tps(cfg)
    assert 50 < tps < 200 """Thermodynamics: energy per token, bare-metal jitter."""

from __future__ import annotations


def energy_per_token(
    gpu_power_w: float,
    tokens_per_sec: float,
) -> float:
    """Energy (Joules) per generated token."""
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    return gpu_power_w / tokens_per_sec


def jitter_ratio(
    jitter_bare_ns: float = 50.0,
    jitter_os_ns: float = 1_000_000.0,
) -> float:
    """Ratio of OS jitter to bare-metal jitter."""
    if jitter_bare_ns <= 0:
        raise ValueError("jitter_bare_ns must be positive")
    return jitter_os_ns / jitter_bare_ns


def heat_balance(
    p_total_w: float,
    h_area: float,
    t_ambient_c: float = 25.0,
) -> float:
    """Steady-state die temperature given power and cooling."""
    if h_area <= 0:
        raise ValueError("h_area must be positive")
    return t_ambient_c + p_total_w / h_area
