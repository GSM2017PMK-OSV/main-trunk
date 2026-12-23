"""Bare-Metal Swarm Organism.

Distributed organism on bare metal: Terminator + Predator + Whale.
"""

__version__ = "0.1.0"

from .fitness import auction, eviction_mask, fitness
from .genome import Genome, merge_genomes
from .model import Node, Swarm, SwarmConfig
from .quorum import bft_quorum, compromise_probability
from .safety import Invariant, safety_game_check
from .thermodynamics import energy_per_token, jitter_ratio
from .topo import diameter_estimate, hierarchical_small_world

__all__ = [
    "Node",
    "Swarm",
    "SwarmConfig",
    "hierarchical_small_world",
    "diameter_estimate",
    "bft_quorum",
    "compromise_probability",
    "fitness",
    "eviction_mask",
    "auction",
    "Genome",
    "merge_genomes",
    "Invariant",
    "safety_game_check",
    "energy_per_token",
    "jitter_ratio",
]
