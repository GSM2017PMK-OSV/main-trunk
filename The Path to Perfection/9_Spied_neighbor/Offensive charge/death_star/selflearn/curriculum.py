"""Учебный план: от простого к сложному, авто-регуляция сложности."""


class Curriculum:
    def __init__(self, start: int = 2, max_n: int = 12, patience: int = 3):
        self.n = start
        self.max_n = max_n
        self.patience = patience
        self._ok = 0

    def update(self, accuracy: float, threshold: float = 0.85) -> int:
        if accuracy >= threshold:
            self._ok += 1
            if self._ok >= self.patience and self.n < self.max_n:
                self.n += 1
                self._ok = 0
        else:
            self._ok = 0
            if accuracy < threshold - 0.2 and self.n > 2:
                self.n -= 1
        return self.n
