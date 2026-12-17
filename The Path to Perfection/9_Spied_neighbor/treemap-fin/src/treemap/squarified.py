from __future__ import annotations
from typing import List, Tuple
from .model import Node

Rect = Tuple[float, float, float, float]  # x, y, w, h


def _worst_ar(row: List[float], thickness: float) -> float:
    if thickness <= 0:
        return float("inf")
    worst = 1.0
    for a in row:
        side = a / thickness
        ar = max(side / thickness, thickness / side)
        worst = max(worst, ar)
    return worst


def _layout_row(row: List[Node], rect: Rect, horizontal: bool) -> List[Rect]:
    """Разложить ряд (список узлов) вдоль стороны прямоугольника."""
    x, y, w, h = rect
    total = sum(n.weight for n in row) or 1.0
    out: List[Rect] = []
    if horizontal:
        thickness = total / w if w > 0 else 0.0
        cx = x
        for n in row:
            seg = n.weight / total * w
            out.append((cx, y, seg, thickness))
            cx += seg
        return out
    else:
        thickness = total / h if h > 0 else 0.0
        cy = y
        for n in row:
            seg = n.weight / total * h
            out.append((x, cy, thickness, seg))
            cy += seg
        return out


def _squarify_children(children: List[Node], rect: Rect, alpha: float = 0.7,
                       prev_rank: dict[str, int] | None = None) -> List[Rect]:
    """Жадный squarified с памятью (alpha=1 — чистый squarified)."""
    if not children:
        return []
    total = sum(c.weight for c in children) or 1.0
    # ключ сортировки: вес + память о прошлой позиции
    prev_rank = prev_rank or {}
    def key(n: Node):
        mem = prev_rank.get(n.name, 0)
        return -(alpha * n.weight / total + (1 - alpha) * mem)

    ordered = sorted(children, key=key)
    rects: List[Rect] = []
    x, y, w, h = rect
    remaining = ordered[:]
    horizontal = w >= h

    while remaining:
        row: List[Node] = []
        row_area = 0.0
        best_ar = float("inf")
        idx = 0
        while idx < len(remaining):
            cand = row + [remaining[idx]]
            cand_area = row_area + remaining[idx].weight
            side = w if horizontal else h
            thickness = cand_area / side if side > 0 else 0.0
            ar = _worst_ar([c.weight for c in cand], thickness)
            if ar <= best_ar:
                row = cand
                row_area = cand_area
                best_ar = ar
                idx += 1
            else:
                break
        row_rects = _layout_row(row, (x, y, w, h), horizontal)
        rects.extend(row_rects)
        # уменьшаем оставшийся прямоугольник
        if horizontal:
            used = row_area / w if w > 0 else 0.0
            y += used
            h -= used
            horizontal = w < h
        else:
            used = row_area / h if h > 0 else 0.0
            x += used
            w -= used
            horizontal = w >= h
        remaining = remaining[idx:]
    return rects


def squarify(node: Node, rect: Rect, alpha: float = 0.7,
             prev_rank: dict[str, int] | None = None) -> None:
    """Рекурсивно разложить дерево в прямоугольник rect."""
    x, y, w, h = rect
    node.x, node.y, node.w, node.h = rect
    if node.is_leaf() or not node.children:
        return
    rects = _squarify_children(node.children, rect, alpha, prev_rank)
    for child, r in zip(node.children, rects):
        squarify(child, r, alpha, prev_rank)
