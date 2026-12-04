"""
Генератор динамических ID на основе треугольных чисел.

Исправления относительно исходника:
- M = (2**32 - 1 + H) mod 2**32 = 0x5A827998
- k = floor(2N) зафиксировано
- Δk = T_k - N
"""
from __future__ import annotations

H_SHA1 = 0x5A827999
P_32 = 0xFFFFFFFF
M = (P_32 + H_SHA1) % (2**32)  # = 0x5A827998
K_FACTOR = 2


def triangular_number(k: int) -> int:
    """T_k = k(k+1)/2."""
    if k < 0:
        raise ValueError("k должно быть >= 0")
    return k * (k + 1) // 2


def delta_k(N: int) -> int:
    """Δk = T_{floor(2N)} - N."""
    if N < 0:
        raise ValueError("N должно быть >= 0")
    k = N * K_FACTOR
    return triangular_number(k) - N


def generate_id(N: int) -> int:
    """ID_N = (T_k ⊕ Δk) mod M."""
    if N < 0:
        raise ValueError("N должно быть >= 0")
    k = N * K_FACTOR
    T_k = triangular_number(k)
    dk = T_k - N
    return (T_k ^ dk) % M
