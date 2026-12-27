"""
Человекочитаемое объяснение: extract_and_explain(A, b).

Возвращает словарь с:
  - kind: feasible / infeasible / degenerate
  - certificate: x или y
  - human: текст на русском
  - check: результат verify_certificate
  - duality: (опционально) связь с LP-двойственностью
"""
from __future__ import annotations
import numpy as np
from .core import farkas_certificate
from .certificates import verify_certificate


def _fmt(v, nd=4):
    return np.array2string(np.asarray(v), precision=nd, suppress_small=True)


def extract_and_explain(A, b, verify_tol=1e-6):
    A = np.asarray(A, float); b = np.asarray(b, float).reshape(-1)
    res = farkas_certificate(A, b)
    chk = verify_certificate(A, b, res, tol=verify_tol)

    if res.kind == "feasible":
        human = (
            "Система совместна. Найден вектор x, удовлетворяющий A x <= b.\n"
            f"x = {_fmt(res.x)}\n"
            f"Максимальное нарушение: {chk['details'].get('max_violation', 0):.3e}"
        )
    elif res.kind == "infeasible":
        human = (
            "Система несовместна. Найден сертификат Фаркаса y:\n"
            f"y = {_fmt(res.y)}\n"
            "Проверка: y >= 0, A^T y = 0, b^T y < 0.\n"
            f"b^T y = {chk['details'].get('b^T_y', float('nan')):.3e}\n"
            "Геометрически: гиперплоскость y^T z = 0 отделяет b от конуса {A x}."
        )
    else:
        human = (
            "Численно вырожденный случай. Сертификат не получен.\n"
            f"Сообщение: {res.message}"
        )

    return {
        "kind": res.kind,
        "certificate": res.x if res.kind == "feasible" else res.y,
        "human": human,
        "check": chk,
        "raw": res,
    }
from .erosion import erode_certificate

def extract_and_explain(A, b, verify_tol=1e-6, with_attention=True, with_erosion=False):
    ...
    if with_erosion:
        er = erode_certificate(A, b, tol=verify_tol)
        out["erosion"] = er.to_dict()
        out["human"] += (
            f"\n\nТочение камня: {len(er.steps)} шагов, "
            f"residual {er.initial_residual:.3e} -> {er.final_residual:.3e} "
            f"(улучшение {er.improvement:.3e}), остановка: {er.stopped_reason}."
        )
    return out
