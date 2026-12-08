"""Death Star — universal quantum blitzkrieg model."""

from .chain import Block, LocalChain
from .config import DEFAULT_CONFIG, ModelConfig
from .core.game import GameModel
from .core.model import BlitzkriegModel
from .crypto import CryptoLayer, SignedLicense
from .defcon import DEFCON, DefconManager
from .general_staff import GeneralStaff, GSloop, Metastrategy
from .ml.agents import CommanderAgent, ScoutAgent, SniperAgent
from .ml.neural import StrategyNet
from .ml.recommender import Recommender
from .notary import Notary, NotaryRecord
from .privilege import PrivilegeInvocation, SelfIncriminationGuard
from .reverse import ReverseProtection
from .rights import Right, RightsRegistry
from .security import SecurityCore, SecurityLoop
from .selflearn import SelfLearnLoop
from .templates import (generate_all, generate_consent_form,
                        generate_license_agreement, generate_nda,
                        generate_payment_split)
from .tz import TimeStamper

__all__ = [
    "ModelConfig",
    "DEFAULT_CONFIG",
    "BlitzkriegModel",
    "GameModel",
    "Recommender",
    "StrategyNet",
    "CommanderAgent",
    "ScoutAgent",
    "SniperAgent",
    "SelfLearnLoop",
    "Experience Memory",
    "GeneralStaff",
    "Metastrategy",
    "GSloop",
    "SecurityLoop",
    "SecurityCore",
    "CryptoLayer",
    "SignedLicense",
    "DefconManager",
    "DEFCON",
    "ReverseProtection",
    "LocalChain",
    "Block",
    "Notary",
    "NotaryRecord",
    "TimeStamper",
    "generate_license_agreement",
    "generate_nda",
    "generate_payment_split",
    "generate_consent_form",
    "generate_all",
    "RightsRegistry",
    "Right",
    "SelfIncriminationGuard",
    "PrivilegeInvocation",
]

__version__ = "0.1.0"
