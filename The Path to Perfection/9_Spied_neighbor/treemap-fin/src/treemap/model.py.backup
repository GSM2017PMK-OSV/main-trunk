from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class Node:
    """Узел дерева файловой системы / финансовой иерархии."""
    name: str
    weight: float = 0.0
    ext: str = ""
    depth: int = 0
    children: List["Node"] = field(default_factory=list)

    # Геометрия, заполняется раскладкой
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    def total_weight(self) -> float:
        if not self.children:
            return self.weight
        return sum(c.total_weight() for c in self.children)

    def is_leaf(self) -> bool:
        return not self.children

    def leaves(self) -> List["Node"]:
        if self.is_leaf():
            return [self]
        out: List[Node] = []
        for c in self.children:
            out.extend(c.leaves())
        return out
