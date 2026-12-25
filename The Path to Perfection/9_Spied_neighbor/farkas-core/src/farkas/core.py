"""
Ядро: для системы A x <= b вернуть либо x, либо разделяющий y.

Идея:
  1) Пытаемся решить A x <= b (LP-упаковка через scipy.linprog).
  2) Если решения нет — решаем двойственную задачу:
        max b^T y  s.t.  A^T y = 0, y >= 0, sum(y) <= 1
     и возвращаем y как сертификат несовместности.
  3) Если и это не даёт строгого b^T y < 0 — задача численно вырождена,
     возвращаем статус "degenerate" с диагностикой.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from dataclasses import dataclass
from typing import Optional


@dataclass
class FarkasResult:
    kind: str                 # "feasible" | "infeasible" | "degenerate"
    x: Optional[np.ndarray]   # сертификат совместности
    y: Optional[np.ndarray]   # сертификат несовместности
    residual: float           # max(0, A x - b) или -b^T y
    message: str


def farkas_certificate(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-9,
    max_y_norm: float = 1.0,
) -> FarkasResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m, n = A.shape
    if b.shape[0] != m:
        raise ValueError("b must have length m = A.shape[0]")

    # --- 1) Прямая задача: найти x с A x <= b ---
    # linprog минимизирует c^T x; нам нужна любая допустимая точка.
    # Ставим c = 0 и ограничения A x <= b.
    res = linprog(
        c=np.zeros(n),
        A_ub=A,
        b_ub=b,
        bounds=[(None, None)] * n,
        method="highs",
    )
    if res.status == 0 and res.x is not None:
        resid = float(np.max(A @ res.x - b))
        if resid <= tol:
            return FarkasResult(
                kind="feasible",
                x=res.x,
                y=None,
                residual=max(0.0, resid),
                message="Найдено x: A x <= b.",
            )

    # --- 2) Двойственная задача: ищем y ---
    # max b^T y  <=>  min (-b)^T y
    # s.t.  A^T y = 0,  y >= 0,  sum(y) <= max_y_norm
    # Ограничение sum(y) <= max_y_norm нужно, чтобы задача была ограничена.
    A_eq = A.T
    b_eq = np.zeros(n)
    A_ub_y = np.ones((1, m))
    b_ub_y = np.array([max_y_norm])
    res_y = linprog(
        c=-b,
        A_ub=A_ub_y,
        b_ub=b_ub_y,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0, None)] * m,
        method="highs",
    )
    if res_y.status == 0 and res_y.x is not None:
        y = res_y.x
        val = float(b @ y)
        # Приводим y к норме 1 для устойчивости
        norm = np.linalg.norm(y)
        if norm > 0:
            y = y / norm
            val = float(b @ y)
        if val < -tol:
            return FarkasResult(
                kind="infeasible",
                x=None,
                y=y,
                residual=-val,
                message="Найдено y: y>=0, A^T y=0, b^T y<0.",
            )

    # --- 3) Численно вырожденный случай ---
    return FarkasResult(
        kind="degenerate",
        x=None,
        y=None,
        residual=float("nan"),
        message=(
            "Не удалось получить строгий сертификат. "
            "Проверьте масштаб A,b или увеличьте max_y_norm/tol."
        ),
    )
