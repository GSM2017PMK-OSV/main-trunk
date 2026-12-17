from __future__ import annotations
import math
from typing import List
from .model import Node


def _ar(w: float, h: float) -> float:
    if w <= 0 or h <= 0:
        return float("inf")
    return max(w / h, h / w)


def mean_ar(node: Node) -> float:
    leaves = node.leaves()
    if not leaves:
        return 0.0
    return sum(_ar(l.w, l.h) for l in leaves) / len(leaves)


def weighted_ar(node: Node) -> float:
    leaves = node.leaves()
    tw = sum(l.weight for l in leaves) or 1.0
    return sum(l.weight * _ar(l.w, l.h) for l in leaves) / tw


def stability(prev: dict[str, tuple[float, float]],
              cur: dict[str, tuple[float, float]],
              diag: float) -> float:
    keys = set(prev) & set(cur)
    if not keys or diag <= 0:
        return 0.0
    acc = 0.0
    for k in keys:
        dx = cur[k][0] - prev[k][0]
        dy = cur[k][1] - prev[k][1]
        acc += math.hypot(dx, dy)
    return acc / (len(keys) * diag)


def readability(node: Node, ar_max: float = 3.0, min_px: float = 16.0) -> float:
    leaves = node.leaves()
    if not leaves:
        return 0.0
    ok = sum(1 for l in leaves if _ar(l.w, l.h) <= ar_max and l.w * l.h >= min_px)
    return ok / len(leaves)
