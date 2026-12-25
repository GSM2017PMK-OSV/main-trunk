"""
JSON-схема ответа агента. Используется для валидации вывода LLM.

Агент ОБЯЗАН вернуть объект, соответствующий FARKAS_RESPONSE_SCHEMA.
"""
from __future__ import annotations
import json
from typing import Any

FARKAS_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["kind", "certificate", "check", "explanation"],
    "additionalProperties": False,
    "properties": {
        "kind": {"enum": ["feasible", "infeasible", "degenerate"]},
        "certificate": {
            "oneOf": [
                {"type": "array", "items": {"type": "number"}},
                {"type": "null"},
            ]
        },
        "check": {
            "type": "object",
            "required": ["ok"],
            "properties": {
                "ok": {"type": "boolean"},
                "details": {"type": "object"},
            },
        },
        "explanation": {"type": "string"},
        "attention": {
            "type": "object",
            "description": "«Внимание камня»: метрики уверенности и предупреждения",
            "properties": {
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "warnings": {"type": "array", "items": {"type": "string"}},
                "residual": {"type": "number"},
                "recommended_action": {"type": "string"},
            },
        },
    },
}


def validate_response(payload: dict) -> tuple[bool, list[str]]:
    """
    Минимальная валидация без внешних зависимостей.
    Возвращает (ok, errors).
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["ответ не объект"]

    for key in ("kind", "certificate", "check", "explanation"):
        if key not in payload:
            errors.append(f"отсутствует поле '{key}'")

    kind = payload.get("kind")
    if kind not in ("feasible", "infeasible", "degenerate"):
        errors.append(f"недопустимый kind: {kind!r}")

    cert = payload.get("certificate")
    if kind in ("feasible", "infeasible"):
        if not isinstance(cert, list) or not all(isinstance(v, (int, float)) for v in cert):
            errors.append("certificate должен быть списком чисел для feasible/infeasible")
    if kind == "degenerate" and cert is not None:
        errors.append("для degenerate certificate должен быть null")

    chk = payload.get("check")
    if not isinstance(chk, dict) or "ok" not in chk:
        errors.append("check должен содержать поле 'ok'")
    elif kind in ("feasible", "infeasible") and chk.get("ok") is not True:
        errors.append("сертификат не прошёл проверку: check.ok != True")

    if not isinstance(payload.get("explanation"), str):
        errors.append("explanation должен быть строкой")

    return (len(errors) == 0, errors)


def dumps_schema() -> str:
    return json.dumps(FARKAS_RESPONSE_SCHEMA, ensure_ascii=False, indent=2)
