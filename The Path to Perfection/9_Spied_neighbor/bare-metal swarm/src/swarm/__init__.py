"""Bare-Metal Swarm Organism.

Distributed organism on bare metal: Terminator + Predator + Whale.
"""

__version__ = "0.1.0"

from .model import Node, Swarm, SwarmConfig
from .topo import hierarchical_small_world, diameter_estimate
from .quorum import bft_quorum, compromise_probability
from .fitness import fitness, eviction_mask, auction
from .genome import Genome, merge_genomes
from .safety import Invariant, safety_game_check
from .thermodynamics import energy_per_token, jitter_ratio

__all__ = [
    "Node", "Swarm", "SwarmConfig",
    "hierarchical_small_world", "diameter_estimate",
    "bft_quorum", "compromise_probability",
    "fitness", "eviction_mask", "auction",
    "Genome", "merge_genomes",
    "Invariant", "safety_game_check",
    "energy_per_token", "jitter_ratio",
]
