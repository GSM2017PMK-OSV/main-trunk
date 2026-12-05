"""Death Star — universal quantum blitzkrieg model."""
from .config import ModelConfig, DEFAULT_CONFIG
from .core.model import BlitzkriegModel
from .core.game import GameModel
from .ml.recommender import Recommender
from .ml.neural import StrategyNet
from .ml.agents import CommanderAgent, ScoutAgent, SniperAgent

__all__ = [
    "ModelConfig", "DEFAULT_CONFIG",
    "BlitzkriegModel", "GameModel",
    "Recommender", "StrategyNet",
    "CommanderAgent", "ScoutAgent", "SniperAgent",
]
__version__ = "0.1.0"
