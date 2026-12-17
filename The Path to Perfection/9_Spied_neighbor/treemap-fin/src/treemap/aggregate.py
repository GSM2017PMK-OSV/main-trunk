from __future__ import annotations
from typing import List
from .model import Node

def aggregate_small(node: Node, min_area: float = 4.0,
                    total_area: float = 1.0) -> Node:
    """Схлопнуть листья с площадью < min_area в псевдоузел «прочее»."""
    if node.is_leaf():
        return node
    total_w = node.total_weight() or 1.0
    k = total_area / total_w
    small: List[Node] = []
    big: List[Node] = []
    for c in node.children:
        if c.is_leaf() and c.weight * k < min_area:
            small.append(c)
        else:
            aggregate_small(c, min_area, total_area)
            big.append(c)
    if len(small) >= 2:
        other = Node(
            name=f"прочее ({len(small)})",
            weight=sum(c.weight for c in small),
            ext="other",
            depth=node.depth + 1,
        )
        big.append(other)
    node.children = big
    return node
