"""Варка: ритм, фазовый переход, готовность."""


class Cooking:
    def __init__(self, cook_min=(8, 10)):
        self.lo, self.hi = cook_min

    def is_ready(self, t_min: float) -> bool:
        return self.lo <= t_min <= self.hi

    def rhythm_score(self, t_min: float) -> float:
        mid = (self.lo + self.hi) / 2
        return float(max(0.0, 1.0 - abs(t_min - mid) / mid))
