"""Cucumber Optimal Eating Model — фундаментальная модель."""
from .model import CucumberModel, ModelParams, Solution
from .physics import PhysicsState
from .social import SocialAgent

__all__ = ["CucumberModel", "ModelParams", "Solution", "PhysicsState", "SocialAgent"]
__version__ = "0.1.0"
