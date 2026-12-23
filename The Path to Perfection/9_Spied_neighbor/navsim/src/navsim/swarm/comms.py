"""Граф связи и связность."""

import numpy as np


def comm_graph(positions: np.ndarray, comm_range: float) -> np.ndarray:
    """A_ij = 1 если ||r_i - r_j|| < r_comm."""
    n = positions.shape[0]
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(positions[i] - positions[j]) < comm_range:
                A[i, j] = A[j, i] = 1.0
    return A


def laplacian(A: np.ndarray) -> np.ndarray:
    D = np.diag(A.sum(axis=1))
    return D - A


def connectivity(L: np.ndarray) -> float:
    """Алгебраическая связность λ_2."""
    eigvals = np.linalg.eigvalsh(L)
    return float(eigvals[1]) if len(eigvals) > 1 else 0.0


def neighbors_list(A: np.ndarray) -> list[list[int]]:
    return [list(np.where(A[i] > 0)[0]) for i in range(A.shape[0])]
