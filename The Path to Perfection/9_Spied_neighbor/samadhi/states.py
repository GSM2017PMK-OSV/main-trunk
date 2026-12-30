"""Классификация уровней самадхи."""

from __future__ import annotations

from enum import Enum

from .model import Consciousness


class SamadhiLevel(str, Enum):
    VYUTTHANA = "vyutthana"        # обычное, рассеянное сознание
    DHARANA = "dharana"            # удержание внимания
    DHYANA = "dhyana"              # непрерывное созерцание
    SAVIKALPA = "savikalpa"        # самадхи «с познанием» (с объектом)
    NIRVIKALPA = "nirvikalpa"      # самадхи «без познания» (без объекта)


def classify_state(c: Consciousness) -> SamadhiLevel:
    """Определить уровень по концентрации и растворению субъекта."""
    conc = c.concentration()
    subj = c.subject_self

    if conc < 0.3:
        return SamadhiLevel.VYUTTHANA
    if conc < 0.6:
        return SamadhiLevel.DHARANA
    if conc < 0.85:
        return SamadhiLevel.DHYANA
    if subj > 0.1:
        return SamadhiLevel.SAVIKALPA
    return SamadhiLevel.NIRVIKALPA
