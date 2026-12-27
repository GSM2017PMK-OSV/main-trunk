"""Проверка сертификатов — это и есть «взвешивание камня»."""
from __future__ import annotations
import numpy as np
from .core import FarkasResult


def verify_certificate(
    A: np.ndarray,
    b: np.ndarray,
    result: FarkasResult,
    tol: float = 1e-7,
) -> dict:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m, n = A.shape
    out = {"kind": result.kind, "ok": False, "details": {}}

    if result.kind == "feasible":
        if result.x is None or result.x.shape != (n,):
            out["details"]["error"] = "x отсутствует или неверной размерности"
            return out
        resid = A @ result.x - b
        ok = bool(np.all(resid <= tol))
        out["ok"] = ok
        out["details"]["max_violation"] = float(np.max(resid))
        return out

    if result.kind == "infeasible":
        if result.y is None or result.y.shape != (m,):
            out["details"]["error"] = "y отсутствует или неверной размерности"
            return out
        y = result.y
        cond_nonneg = bool(np.all(y >= -tol))
        cond_orth = float(np.max(np.abs(A.T @ y))) <= tol * max(1.0, float(np.linalg.norm(y)))
        cond_neg = float(b @ y) < -tol
        out["ok"] = cond_nonneg and cond_orth and cond_neg
        out["details"] = {
            "y_nonneg": cond_nonneg,
            "A^T_y_zero": cond_orth,
            "b^T_y_negative": cond_neg,
            "b^T_y": float(b @ y),
        }
        return out

    out["details"]["message"] = result.message
    return out
