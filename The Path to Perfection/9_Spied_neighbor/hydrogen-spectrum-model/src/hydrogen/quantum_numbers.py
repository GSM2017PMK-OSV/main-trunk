"""Полный набор квантовых чисел (n, l, m, s) и правила заполнения."""
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    n: int          # главное
    l: int          # орбитальное: 0..n-1
    m: int          # магнитное: -l..l
    s: float = 0.5  # спин электрона

    def __post_init__(self):
        if not (1 <= self.n):
            raise ValueError("n >= 1")
        if not (0 <= self.l < self.n):
            raise ValueError("0 <= l < n")
        if not (-self.l <= self.m <= self.l):
            raise ValueError("-l <= m <= l")

    @property
    def j(self) -> float:
        """Полный момент j = l ± 1/2."""
        return self.l + 0.5 if self.l == 0 else None  # для l=0 только +1/2


def all_states_for_n(n: int) -> list[State]:
    """Все (l, m) для данного n; число = n^2 (без учёта спина)."""
    out = []
    for l in range(n):
        for m in range(-l, l + 1):
            out.append(State(n, l, m))
    return out


def spectroscopic_letter(l: int) -> str:
    """l -> s, p, d, f, g, ..."""
    return "spdfghiklmnoq"[l] if l < 13 else f"[{l}]"
