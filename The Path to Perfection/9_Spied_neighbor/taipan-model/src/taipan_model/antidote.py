"""Математическое «противоядие»: ускоренное выведение токсина.

Это НЕ медицинский антидот. Это параметр модели, снижающий концентрации
C_T и C_E после момента t0.
"""

from dataclasses import replace
from .parameters import ModelParameters


def with_antidote(params: ModelParameters, t0: float, clearance: float) -> ModelParameters:
    """Вернуть копию параметров с включённым математическим «противоядием»."""
    return replace(
        params,
        antidote_enabled=True,
        antidote_time_min=t0,
        antidote_clearance=clearance,
    )


def without_antidote(params: ModelParameters) -> ModelParameters:
    return replace(params, antidote_enabled=False)
