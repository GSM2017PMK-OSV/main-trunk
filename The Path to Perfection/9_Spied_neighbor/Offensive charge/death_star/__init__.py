"""Death Star — universal quantum blitzkrieg model."""
from .config import ModelConfig, DEFAULT_CONFIG
from .core.model import BlitzkriegModel
from .core.game import GameModel
from .ml.recommender import Recommender
from .ml.neural import StrategyNet
from .ml.agents import CommanderAgent, ScoutAgent, SniperAgent
from .selflearn import SelfLearnLoop, ExperienceMemory
from .general_staff import GeneralStaff, Metastrategy, GSloop
from .security import SecurityLoop, SecurityCore

__all__ = [
    "ModelConfig", "DEFAULT_CONFIG",
    "BlitzkriegModel", "GameModel",
    "Recommender", "StrategyNet",
    "CommanderAgent", "ScoutAgent", "SniperAgent",
    "SelfLearnLoop", "Experience Memory", 
    "GeneralStaff", "Metastrategy", 
    "GSloop", "SecurityLoop", "SecurityCore"
]

__version__ = "0.1.0"
