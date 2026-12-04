from itertools import combinations

import numpy as np


def compute_intersection_volume(widths: list) -> float:
    if len(widths) != 3:
        raise ValueError("Нужно ровно три ширины полос")
    return 8 * np.prod(widths)


def compute_intersection_area(w1: float, w2: float) -> float:
    return 4 * w1 * w2


def compute_diagonal(widths: list) -> float:
    return np.sqrt(sum((2 * w) ** 2 for w in widths))


def compute_center(thresholds: list) -> tuple:
    return tuple(thresholds)


def all_pairwise_areas(widths: dict) -> dict:
    result = {}
    for i, j in combinations(widths.keys(), 2):
        result[(i, j)] = compute_intersection_area(widths[i], widths[j])
    return result


def all_triple_volumes(widths: dict) -> dict:
    result = {}
    for i, j, k in combinations(widths.keys(), 3):
        result[(i, j, k)] = compute_intersection_volume([widths[i], widths[j], widths[k]])
    return result
