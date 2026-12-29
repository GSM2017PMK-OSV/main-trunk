"""Categorical formulation: basis -> interpretations as a functor."""

from dataclasses import dataclass
from typing import Callable, Any

from .basis import Axiom, BASIS
from .interpretations import ALL_INTERPRETATIONS, Interpretation


@dataclass
class Obj:
    name: str
    payload: Any


@dataclass
class Morphism:
    src: Obj
    dst: Obj
    fn: Callable[[Any], Any]


class Category:
    """Minimal category: objects + composable morphisms."""

    def __init__(self, objects: list[Obj]):
        self.objects = {o.name: o for o in objects}
        self.morphisms: list[Morphism] = []

    def add(self, m: Morphism):
        self.morphisms.append(m)

    def compose(self, *ms: Morphism) -> Any:
        fn = lambda x: x
        for m in ms:
            prev = fn
            fn = lambda x, m=m, prev=prev: m.fn(prev(x))
        return fn


def basis_category() -> Category:
    """Category whose objects are axioms, morphisms are inclusions."""
    objs = [Obj(a.value, a) for a in BASIS]
    cat = Category(objs)
    # identity morphisms only (discrete category on basis)
    for a in BASIS:
        o = cat.objects[a.value]
        cat.add(Morphism(o, o, lambda x: x))
    return cat


def interpretation_category() -> Category:
    """Category whose objects are interpretations."""
    objs = [Obj(i.name, i) for i in ALL_INTERPRETATIONS]
    cat = Category(objs)
    for i in ALL_INTERPRETATIONS:
        o = cat.objects[i.name]
        cat.add(Morphism(o, o, lambda x: x))
    return cat


def odysseus_functor() -> dict[str, str]:
    """Functor: axiom -> interpretation (bijection)."""
    return {i.rejected.value: i.name for i in ALL_INTERPRETATIONS}


def verify_functor_bijection() -> bool:
    f = odysseus_functor()
    return set(f.keys()) == {a.value for a in BASIS} and len(f) == 7
