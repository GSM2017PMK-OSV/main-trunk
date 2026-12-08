"""Квантовые операторы: H, QFT, U_f, измерение."""

import numpy as np


def hadamard(n: int) -> np.ndarray:
    """H^⊗n для n кубитов."""
    H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    H = np.array([[1]], dtype=complex)
    for _ in range(n):
        H = np.kron(H, H1)
    return H


def qft(n: int) -> np.ndarray:
    """QFT на 2^n измерениях."""
    N = 2**n
    omega = np.exp(2j * np.pi / N)
    Q = np.zeros((N, N), dtype=complex)
    for x in range(N):
        for y in range(N):
            Q[x, y] = omega ** (x * y)
    return Q / np.sqrt(N)


def oracle(f, n: int, m: int = 1) -> np.ndarray:
    """U_f: |x>|b> -> |x>|b xor f(x)>."""
    N = 2**n
    M = 2**m
    U = np.zeros((N * M, N * M), dtype=complex)
    for x in range(N):
        for b in range(M):
            U[(x, b ^ f(x)), (x, b)] = 1.0
    return U


def measure(state: np.ndarray, shots: int = 1) -> list[int]:
    """Измерение с вероятностями |amp|^2."""
    probs = np.abs(state) ** 2
    probs = probs / probs.sum()
    return list(np.random.choice(len(state), size=shots, p=probs))
