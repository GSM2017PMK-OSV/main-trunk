"""Categorical formulation of the '5 of 9' model."""

from dataclasses import dataclass
from typing import Callable, Any
from itertools import combinations

from .basis9 import Axiom9, BASIS9, ODYSSEUS_ORDER9, rank9


@dataclass
class Obj:
    name: str
    payload: Any


@dataclass
class Morphism:
    src: Obj
    dst: Obj
    fn: Callable[[Any], Any]
    label: str = ""


class Category:
    def __init__(self, objects: list[Obj]):
        self.objects = {o.name: o for o in objects}
        self.morphisms: list[Morphism] = []

    def add(self, m: Morphism):
        self.morphisms.append(m)

    def compose(self, *ms: Morphism) -> Callable[[Any], Any]:
        def fn(x):
            for m in ms:
                x = m.fn(x)
            return x
        return fn

    def hom(self, src: str, dst: str) -> list[Morphism]:
        return [m for m in self.morphisms if m.src.name == src and m.dst.name == dst]


def interpretation_objects() -> list[Obj]:
    """126 objects, one per 4-rejection interpretation."""
    out = []
    for rej in combinations(BASIS9, 4):
        rej_sorted = tuple(sorted(rej, key=rank9))
        name = "rej[" + ",".join(a.value for a in rej_sorted) + "]"
        out.append(Obj(name, frozenset(rej)))
    return out


def basis_objects() -> list[Obj]:
    return [Obj(a.value, a) for a in BASIS9]


def projection_functor() -> dict[str, tuple[str, ...]]:
    """Each interpretation maps to its 4 rejected axioms."""
    result = {}
    for rej in combinations(BASIS9, 4):
        rej_sorted = tuple(sorted(rej, key=rank9))
        name = "rej[" + ",".join(a.value for a in rej_sorted) + "]"
        result[name] = tuple(a.value for a in rej_sorted)
    return result


def verify_projection_4_to_1() -> bool:
    """Each axiom appears in C(8,3) = 56 rejections."""
    f = projection_functor()
    counts = {}
    for _, values in f.items():
        for v in values:
            counts[v] = counts.get(v, 0) + 1
    return all(c == 56 for c in counts.values())


def verify_no_bijection() -> bool:
    """126 != 9: no bijection basis <-> interpretations."""
    return len(interpretation_objects()) != len(basis_objects())


def restrict_to_basis_order() -> list[tuple[str, int]]:
    """Order interpretations by rank signature."""
    out = []
    for rej in combinations(BASIS9, 4):
        sig = tuple(sorted(rank9(a) for a in rej))
        name = "rej[" + ",".join(a.value for a in sorted(rej, key=rank9)) + "]"
        out.append((name, sig))
    return sorted(out, key=lambda x: x[1])
