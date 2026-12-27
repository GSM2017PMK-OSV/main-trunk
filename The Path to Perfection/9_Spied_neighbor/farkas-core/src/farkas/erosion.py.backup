"""
«Вода камень точит» — итеративное уточнение сертификата Фаркаса.

Агент не просто предъявляет x или y, а многократно «точит» его:
  - удаляет избыточные строки A (не влияющие на сертификат);
  - усиливает слабые компоненты y (где b^T y мал по модулю);
  - перемасштабирует y к канонической норме;
  - отслеживает историю: residual, support, confidence на каждом шаге.

Остановка:
  - сертификат стабилен (residual не улучшается);
  - достигнут max_iter;
  - достигнут tol.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .core import farkas_certificate, FarkasResult
from .certificates import verify_certificate
from .attention import attention_report


@dataclass
class ErosionStep:
    iteration: int
    kind: str
    residual: float
    support_size: int
    confidence: float
    action: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class ErosionResult:
    final: FarkasResult
    steps: list[ErosionStep]
    stopped_reason: str
    initial_residual: float
    final_residual: float
    improvement: float

    def to_dict(self) -> dict:
        return {
            "stopped_reason": self.stopped_reason,
            "initial_residual": self.initial_residual,
            "final_residual": self.final_residual,
            "improvement": self.improvement,
            "n_steps": len(self.steps),
            "steps": [s.__dict__ for s in self.steps],
        }


def _support(y: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Индексы ненулевых компонент y."""
    return np.where(np.abs(y) > tol)[0]


def _residual_of(A, b, res: FarkasResult) -> float:
    if res.kind == "feasible" and res.x is not None:
        return float(max(0.0, np.max(A @ res.x - b)))
    if res.kind == "infeasible" and res.y is not None:
        return float(max(0.0, -(b @ res.y)))
    return float("inf")


def _prune_redundant_rows(A, b, y, tol=1e-8):
    """
    Удаляет строки, где y_i == 0: они не участвуют в сертификате.
    Возвращает (A_new, b_new, y_new) с тем же сертификатом по смыслу.
    """
    mask = np.abs(y) > tol
    if mask.sum() == 0:
        return A, b, y
    return A[mask], b[mask], y[mask]


def _rescale_y(y: np.ndarray) -> np.ndarray:
    """Каноническая норма: ||y||_1 = 1 (если y >= 0)."""
    s = np.sum(np.abs(y))
    if s <= 0:
        return y
    return y / s


def erode_certificate(
    A: np.ndarray,
    b: np.ndarray,
    max_iter: int = 8,
    tol: float = 1e-9,
    patience: int = 2,
) -> ErosionResult:
    """
    «Точит» сертификат до устойчивой формы.

    На каждом шаге:
      1) получаем сертификат;
      2) измеряем residual и support;
      3) если infeasible — удаляем строки с y_i=0 и перемасштабируем y;
      4) если feasible — пытаемся улучшить x через повторное решение
         на усечённой системе (убираем неактивные ограничения).
    """
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    steps: list[ErosionStep] = []

    res = farkas_certificate(A, b, tol=tol)
    initial_res = _residual_of(A, b, res)
    best_res = initial_res
    best_res_obj = res
    no_improve = 0

    for it in range(max_iter):
        att = attention_report(A, b, res, tol=max(tol, 1e-7))
        support_size = 0
        action = "none"

        if res.kind == "infeasible" and res.y is not None:
            y = res.y
            support = _support(y)
            support_size = int(support.size)
            # 1) удалить избыточные строки
            A2, b2, y2 = _prune_redundant_rows(A, b, y)
            # 2) перемасштабировать y
            y2 = _rescale_y(y2)
            # 3) пересчитать на усечённой системе
            res2 = farkas_certificate(A2, b2, tol=tol)
            if res2.kind == "infeasible" and res2.y is not None:
                # вложить y2 обратно в исходную размерность
                y_full = np.zeros_like(y)
                y_full[support] = y2
                res2.y = y_full
                res2.kind = "infeasible"
            action = f"prune_rows({A.shape[0]}->{A2.shape[0]}) + rescale_y"
            A, b, res = A2, b2, res2

        elif res.kind == "feasible" and res.x is not None:
            # убрать неактивные ограничения (A x < b - tol)
            slack = b - A @ res.x
            active = slack <= tol * 10
            support_size = int(active.sum())
            if active.sum() < A.shape[0]:
                A2, b2 = A[active], b[active]
                res2 = farkas_certificate(A2, b2, tol=tol)
                if res2.kind == "feasible" and res2.x is not None:
                    res2.x = res.x  # сохраняем исходный x
                    res2.kind = "feasible"
                action = f"prune_inactive({A.shape[0]}->{A2.shape[0]})"
                A, b, res = A2, b2, res2
            else:
                action = "no_prune"

        resid = _residual_of(A, b, res)
        if resid < best_res - tol:
            best_res = resid
            best_res_obj = res
            no_improve = 0
        else:
            no_improve += 1

        steps.append(ErosionStep(
            iteration=it,
            kind=res.kind,
            residual=resid,
            support_size=support_size,
            confidence=att.confidence,
            action=action,
            warnings=list(att.warnings),
        ))

        if no_improve >= patience:
            stopped = "no_improvement"
            break
        if best_res <= tol:
            stopped = "reached_tol"
            break
    else:
        stopped = "max_iter"

    return ErosionResult(
        final=best_res_obj,
        steps=steps,
        stopped_reason=stopped,
        initial_residual=initial_res,
        final_residual=best_res,
        improvement=initial_res - best_res,
    )
