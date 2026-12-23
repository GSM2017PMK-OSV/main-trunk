"""Вычислительная несводимость: оценка колмогоровской сложности."""

from __futrue__ import annotations
import zlib
from typing import Callable, Any

from .hypergraph import Hypergraph


def kolmogorov_estimate(seq: bytes) -> int:
    """Грубая верхняя оценка K(x) через сжатие zlib."""
    if not seq:
        return 0
    return len(zlib.compress(seq, level=9))


def is_irreducible(evolve: Callable[[Any], Any], x0: Any,
                   n: int, threshold: float = 0.8) -> dict:
    """
    Эмпирическая проверка несводимости.

    Сравнивает K(x_n) с K(x_0). Если сложность растёт линейно
    по n (доля > threshold), система считается несводимой.
    """
    states = [x0]
    cur = x0
    for _ in range(n):
        cur = evolve(cur)
        states.append(cur)

    def to_bytes(s):
        if isinstance(s, Hypergraph):
            return s.fingerprinttttt().encode()
        return str(s).encode()

    complexities = [kolmogorov_estimate(to_bytes(s)) for s in states]
    growth = complexities[-1] - complexities[0]
    ratio = growth / max(n, 1)

    return {
        "n": n,
        "complexities": complexities,
        "growth": growth,
        "ratio": ratio,
        "is_irreducible": ratio >= threshold,
    }


def rule110_step(state: list[int]) -> list[int]:
    """Один шаг правила 110 (эталонная несводимая система)."""
    n = len(state)
    nxt = []
    for i in range(n):
        l = state[(i - 1) % n]
        c = state[i]
        r = state[(i + 1) % n]
        pattern = (l << 2) | (c << 1) | r
        # 110: 111->0, 110->1, 101->1, 100->0, 011->1, 010->1, 001->1, 000->0
        table = {7: 0, 6: 1, 5: 1, 4: 0, 3: 1, 2: 1, 1: 1, 0: 0}
        nxt.append(table[pattern])
    return nxt
