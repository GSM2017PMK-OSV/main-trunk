"""Kiss mastery mathematical model."""

from .config import ModelConfig
from .dynamics import head_rhs, simulate_head
from .saliva import saliva_rhs, simulate_saliva
from .synchronization import kuramoto_rhs, simulate_kuramoto
from .control import pd_control, simulate_leader_follower
from .quality import quality_functional

__all__ = [
    "ModelConfig",
    "head_rhs",
    "simulate_head",
    "saliva_rhs",
    "simulate_saliva",
    "kuramoto_rhs",
    "simulate_kuramoto",
    "pd_control",
    "simulate_leader_follower",
    "quality_functional",
]
