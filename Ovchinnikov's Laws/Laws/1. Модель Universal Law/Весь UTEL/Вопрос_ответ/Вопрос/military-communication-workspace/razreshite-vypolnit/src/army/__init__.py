"""Армейская модель + элемент «Эфир»."""

from .ontology import ArmyAgent, ArmyContext
from .axioms import is_partial_order, is_legit_authority, is_valid_request
from .transformation import (
    abduce_inverse, verbalize, lexical_replace,
    syntactic_reconstruct, modal_legitimize, transform,
)
from .legitimacy import Legitimacy
from .communication import Answer, respond, cycle
from .metrics import success
from .culture import Culture, vertical_form
from .bridge import from_civil, route, Environment
from .aether import (
    Aether, AetherState, AetherParams, AetherEngine,
    arouse, complete_cycle, decay,
    simulate_nymphomania, craving_curve,
)
from .aether_bridge import route_with_aether, pleasure_loop

__all__ = [
    "ArmyAgent", "ArmyContext",
    "is_partial_order", "is_legit_authority", "is_valid_request",
    "abduce_inverse", "verbalize", "lexical_replace",
    "syntactic_reconstruct", "modal_legitimize", "transform",
    "Legitimacy", "Answer", "respond", "cycle",
    "success", "Culture", "vertical_form",
    "from_civil", "route", "Environment",
    "Aether", "AetherState", "AetherParams", "AetherEngine",
    "arouse", "complete_cycle", "decay",
    "simulate_nymphomania", "craving_curve",
    "route_with_aether", "pleasure_loop",
]
