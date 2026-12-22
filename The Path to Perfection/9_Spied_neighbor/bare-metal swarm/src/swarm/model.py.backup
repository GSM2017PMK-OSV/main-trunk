"""Core swarm model: node, state, dynamics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class SwarmConfig:
    """Configuration of the swarm organism."""

    n_nodes: int = 1000
    cluster_size: int = 16
    long_link_prob: float = 0.01
    # Node physics
    tokens_per_sec_max: float = 166.0
    gpu_power_w: float = 350.0
    mem_bandwidth_gbps: float = 936.0
    active_params: float = 3.0e9
    bytes_per_param: int = 2
    # Safety / BFT
    byzantine_fraction: float = 1.0 / 3.0
    # Fitness weights
    alpha: float = 1.0
    beta: float = 0.01
    gamma: float = 10.0
    delta: float = 0.5
    # Predation
    evict_threshold: float = 0.1
    evict_window: int = 10
    # Thermodynamics
    temp_crit_c: float = 85.0


@dataclass
class Node:
    """A single bare-metal node."""

    id: int
    tokens_per_sec: float = 0.0
    temp_c: float = 40.0
    errors: int = 0
    reputation: float = 1.0
    alive: bool = True
    bank: str = "A"  # active code bank: "A" or "B"
    fitness_history: list[float] = field(default_factory=list)

    def memory_bound_tps(self, cfg: SwarmConfig) -> float:
        """Theoretical upper bound from memory bandwidth."""
        return cfg.mem_bandwidth_gbps * 1e9 / (
            2 * cfg.active_params * cfg.bytes_per_param
        )


@dataclass
class Swarm:
    """The organism: collection of nodes + global state."""

    cfg: SwarmConfig
    nodes: list[Node] = field(default_factory=list)
    generation: int = 0
    genome_version: int = 0

    @classmethod
    def create(cls, cfg: SwarmConfig) -> "Swarm":
        nodes = [Node(id=i) for i in range(cfg.n_nodes)]
        return cls(cfg=cfg, nodes=nodes)

    def alive_nodes(self) -> list[Node]:
        return [n for n in self.nodes if n.alive]

    def total_throughput(self) -> float:
        return sum(n.tokens_per_sec for n in self.alive_nodes())

    def step(self, dt: float = 1.0, rng: Optional[np.random.Generator] = None) -> None:
        """Advance the swarm by one tick."""
        rng = rng or np.random.default_rng()
        for n in self.nodes:
            if not n.alive:
                continue
            # Throughput with saturation (anti-monopoly)
            load = rng.uniform(0.5, 1.0)
            n.tokens_per_sec = self.cfg.tokens_per_sec_max / (1.0 + load)
            # Temperature rises with load
            n.temp_c += 0.1 * load * rng.uniform(0.5, 1.5)
            n.temp_c -= 0.05 * (n.temp_c - 40.0)
            # Random errors
            if rng.random() < 1e-4:
                n.errors += 1
        self.generation += 1
