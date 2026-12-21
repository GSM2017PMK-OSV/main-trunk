"""phase-thought: поле фаз, порядок R, модель Курамото."""

from .core import PhaseState, PhaseModel
from .field import PhaseField
from .training import train_field, evaluate_field
from .visualization import (
    plot_circle,
    plot_order,
    plot_synchronization,
)

__version__ = "1.0.0"
__all__ = [
    "PhaseState",
    "PhaseModel",
    "PhaseField",
    "train_field",
    "evaluate_field",
    "plot_circle",
    "plot_order",
    "plot_synchronization",
]
