"""
Связь с LP-двойственностью и минимаксом фон Неймана.

Прямая задача (P):  max c^T x  s.t.  A x <= b
Двойственная (D):   min b^T y  s.t.  A^T y = c, y >= 0

Сильная двойственность: если обе допустимы, opt(P) = opt(D).

Минимакс (игра с нулевой суммой):
  max_x min_y x^T M y = min_y max_x x^T M y = V
сводится к паре двойственных LP.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from dataclasses import dataclass
from typing import Optional


@dataclass
class LPResult:
    status: str
    value: Optional[float]
    x: Optional[np.ndarray]
    y: Optional[np.ndarray]
    gap: Optional[float]


def solve_primal_dual(A, b, c):
    A = np.asarray(A, float); b = np.asarray(b, float).reshape(-1)
    c = np.asarray(c, float).reshape(-1)
    m, n = A.shape

    # P: max c^T x  <=>  min (-c)^T x
    P = linprog(c=-c, A_ub=A, b_ub=b, bounds=[(None, None)] * n, method="highs")

    # D: min b^T y  s.t. A^T y = c, y >= 0
    D = linprog(c=b, A_eq=A.T, b_eq=c, bounds=[(0, None)] * m, method="highs")

    p_val = None if P.status != 0 else float(c @ P.x)
    d_val = None if D.status != 0 else float(b @ D.y)
    gap = None
    if p_val is not None and d_val is not None:
        gap = abs(p_val - d_val)

    status = "optimal" if (P.status == 0 and D.status == 0) else "non-optimal"
    return LPResult(
        status=status,
        value=p_val if p_val is not None else d_val,
        x=P.x if P.status == 0 else None,
        y=D.y if D.status == 0 else None,
        gap=gap,
    )


def minimax_value(M: np.ndarray):
    """
    Значение игры с нулевой суммой для матрицы выигрышей M (m x n).
    Игрок 1 максимизирует (строки), игрок 2 минимизирует (столбцы).

    LP игрока 1: max v  s.t.  M^T p >= v, sum p = 1, p >= 0
    LP игрока 2: min w  s.t.  M q <= w,   sum q = 1, q >= 0
    """
    M = np.asarray(M, float)
    m, n = M.shape

    # Игрок 1: переменные (p_1..p_m, v)
    # max v  <=>  min -v
    # ограничения: -M^T p + v * 1 <= 0 ; sum p = 1 ; p >= 0 ; v свободно
    c1 = np.zeros(m + 1); c1[-1] = -1.0
    A_ub1 = np.hstack([-M.T, np.ones((n, 1))])
    b_ub1 = np.zeros(n)
    A_eq1 = np.zeros((1, m + 1)); A_eq1[0, :m] = 1.0
    b_eq1 = np.array([1.0])
    bounds1 = [(0, None)] * m + [(None, None)]
    r1 = linprog(c1, A_ub=A_ub1, b_ub=b_ub1, A_eq=A_eq1, b_eq=b_eq1,
                 bounds=bounds1, method="highs")

    # Игрок 2: переменные (q_1..q_n, w)
    # min w
    # ограничения: M q - w * 1 <= 0 ; sum q = 1 ; q >= 0 ; w свободно
    c2 = np.zeros(n + 1); c2[-1] = 1.0
    A_ub2 = np.hstack([M, -np.ones((m, 1))])
    b_ub2 = np.zeros(m)
    A_eq2 = np.zeros((1, n + 1)); A_eq2[0, :n] = 1.0
    b_eq2 = np.array([1.0])
    bounds2 = [(0, None)] * n + [(None, None)]
    r2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq2,
                 bounds=bounds2, method="highs")

    if r1.status != 0 or r2.status != 0:
        return {"status": "failed", "v1": None, "v2": None, "p": None, "q": None}

    v1 = float(r1.x[-1]); p = r1.x[:m]
    v2 = float(r2.x[-1]); q = r2.x[:n]
    return {
        "status": "ok",
        "v1": v1, "v2": v2,
        "gap": abs(v1 - v2),
        "p": p, "q": q,
        "minimax_equal": abs(v1 - v2) < 1e-6,
    }
