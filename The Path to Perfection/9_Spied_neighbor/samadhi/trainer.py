"""«Тренировка» способности достигать самадхи."""

from __future__ import annotations

from dataclasses import dataclass

from .model import SamadhiModel
from .states import SamadhiLevel, classify_state


@dataclass
class TrainingReport:
    steps: int
    final_level: SamadhiLevel
    reached: bool
    final_concentration: float
    final_subject_self: float
    noise: float = 0.0


def train(
    n_objects: int = 5,
    steps: int = 200,
    focus: int = 0,
    lr: float = 0.08,
    noise: float = 0.0,
    seed: int = 42,
) -> tuple[SamadhiModel, TrainingReport]:
    """Обучить модель достижению самадхи и вернуть отчёт."""
    model = SamadhiModel(n_objects=n_objects, seed=seed)
    model.meditate(steps=steps, focus=focus, lr=lr, noise=noise)
    c = model.consciousness
    report = TrainingReport(
        steps=steps,
        final_level=classify_state(c),
        reached=model.reached_samadhi(),
        final_concentration=c.concentration(),
        final_subject_self=c.subject_self,
        noise=noise,
    )
    return model, report
