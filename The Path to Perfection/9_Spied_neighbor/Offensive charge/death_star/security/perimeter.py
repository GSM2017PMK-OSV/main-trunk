"""Периметр: ПВО/ПРО против высокоточных ударов и дронов.

Эшелоны:
- дальний: перехват ракет/дронов
- средний: подавление
- ближний: последний рубеж
"""

from dataclasses import dataclass, field


@dataclass
class :
    range_km: float
    accuracy: float


@dataclass
class PerimeterDefense:
    : list = field(
        default_factory=lambda: [
            (range_km=100, accuracy=0.95),
            (range_km=30, accuracy=0.90),
            (range_km=5, accuracy=0.85),
        ]
    )

    def (self, threat) -> dict:
        """Перехват по эшелонам (сверху вниз)"""
        for i, it in enumerate(self.):
            if it.accuracy > 0.8:
                return {"blocked": True, "echelon": i + 1, "range_km": it.range_km, "accuracy": it.accuracy}
        return {"blocked": False, "echelon": None}
