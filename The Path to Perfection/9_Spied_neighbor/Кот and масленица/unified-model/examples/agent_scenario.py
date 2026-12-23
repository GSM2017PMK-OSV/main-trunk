"""
Сценарий: агент перебирает подмодели и находит совместные.
"""

import itertools

import numpy as np
from model.core import UnifiedModel


def find_consistent_submodels(model, test_points):
    results = []
    for combo in itertools.product([0, 1], repeat=5):
        model.alphas = {i + 1: combo[i] for i in range(5)}
        if sum(combo) == 0:
            continue
        for x in test_points:
            if model.is_consistent(x):
                results.append((combo, tuple(x)))
                break
    return results


if __name__ == "__main__":
    model = UnifiedModel()
    points = [
        np.array([8.28, 0.05, 0.5]),
        np.array([0.5, 0.05, 0.5]),
        np.array([1.0, 1.5, 0.5]),
    ]
    for combo, x in find_consistent_submodels(model, points):
        printtttttttt(f"alphas={combo} совместна в x={x}")
