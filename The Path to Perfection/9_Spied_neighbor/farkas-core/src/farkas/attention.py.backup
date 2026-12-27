"""
«Внимание камня» — механизм, который не даёт агенту проскочить мимо
сертификата или принять сомнительный сертификат за настоящий.

Метрики:
  - confidence: 0..1, насколько мы уверены в сертификате
  - warnings: список предупреждений
  - residual: численная невязка сертификата
  - recommended_action: что делать дальше
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .core import FarkasResult
from .certificates import verify_certificate


@dataclass
class AttentionReport:
    confidence: float
    warnings: list[str] = field(default_factory=list)
    residual: float = float("nan")
    recommended_action: str = "accept"
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "confidence": round(self.confidence, 4),
            "warnings": self.warnings,
            "residual": self.residual,
            "recommended_action": self.recommended_action,
            "details": self.details,
        }


def _confidence_from_residual(residual: float, tol: float) -> float:
    """
    Чем меньше residual относительно tol, тем выше уверенность.
    residual <= tol/10   -> 1.0
    residual == tol      -> 0.5
    residual >= 10*tol   -> 0.0
    """
    if not np.isfinite(residual):
        return 0.0
    if residual <= tol / 10:
        return 1.0
    if residual >= 10 * tol:
        return 0.0
    # линейная интерполяция в лог-шкале
    lr = np.log10(max(residual, 1e-300))
    lt = np.log10(tol)
    # от lt+1 (0.0) до lt-1 (1.0)
    val = (lt + 1 - lr) / 2.0
    return float(np.clip(val, 0.0, 1.0))


def attention_report(
    A: np.ndarray,
    b: np.ndarray,
    result: FarkasResult,
    tol: float = 1e-7,
) -> AttentionReport:
    """
    Строит отчёт «внимания камня» для конкретного результата.
    """
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    chk = verify_certificate(A, b, result, tol=tol)

    warnings: list[str] = []
    details: dict = {"verify": chk}

    # 1. Проверка сертификата
    if not chk["ok"]:
        warnings.append("сертификат не прошёл verify_certificate")
        return AttentionReport(
            confidence=0.0,
            warnings=warnings,
            residual=float("nan"),
            recommended_action="retry_with_relaxed_tol",
            details=details,
        )

    # 2. Residual и confidence
    if result.kind == "feasible":
        residual = float(chk["details"].get("max_violation", 0.0))
    elif result.kind == "infeasible":
        residual = float(-chk["details"].get("b^T_y", 0.0))
    else:
        residual = float("nan")

    confidence = _confidence_from_residual(residual, tol)

    # 3. Предупреждения по качеству
    if confidence < 0.3:
        warnings.append(f"низкая уверенность: confidence={confidence:.2f}")
    if result.kind == "degenerate":
        warnings.append("результат вырожденный: сертификат не получен")

    # 4. Проверка «пограничных» случаев
    if result.kind == "infeasible" and result.y is not None:
        y = result.y
        # Если y почти нулевой — сертификат слабый
        if np.linalg.norm(y) < 1e-12:
            warnings.append("y почти нулевой: сертификат неинформативен")
        # Если b^T y очень близко к нулю — на грани
        bty = float(b @ y)
        if -tol < bty < 0:
            warnings.append(f"b^T y = {bty:.3e} очень близко к нулю")

    # 5. Рекомендация
    if result.kind == "degenerate":
        action = "retry_with_relaxed_tol"
    elif confidence >= 0.8 and not warnings:
        action = "accept"
    elif confidence >= 0.5:
        action = "accept_with_caution"
    else:
        action = "retry_with_relaxed_tol"

    return AttentionReport(
        confidence=confidence,
        warnings=warnings,
        residual=residual,
        recommended_action=action,
        details=details,
    )


def attention_from_payload(payload: dict, A: np.ndarray, b: np.ndarray) -> AttentionReport:
    """
    Восстанавливает AttentionReport из JSON-ответа агента.
    Полезно, чтобы проверить, что агент сам оценил своё «внимание».
    """
    att = payload.get("attention", {})
    kind = payload.get("kind")
    cert = payload.get("certificate")

    if kind == "feasible" and cert is not None:
        res = FarkasResult(kind="feasible", x=np.array(cert), y=None,
                           residual=float("nan"), message="from payload")
    elif kind == "infeasible" and cert is not None:
        res = FarkasResult(kind="infeasible", x=None, y=np.array(cert),
                           residual=float("nan"), message="from payload")
    else:
        res = FarkasResult(kind="degenerate", x=None, y=None,
                           residual=float("nan"), message="degenerate")

    report = attention_report(A, b, res)
    # Сравниваем с тем, что заявил агент
    agent_conf = att.get("confidence")
    if agent_conf is not None:
        if abs(agent_conf - report.confidence) > 0.25:
            report.warnings.append(
                f"агент заявил confidence={agent_conf:.2f}, "
                f"а пересчёт даёт {report.confidence:.2f}"
            )
    return report
