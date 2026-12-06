"""Цикл: запрос → ответ."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from .ontology import ArmyAgent, ArmyContext
from .transformation import VerticalRequest, transform
from mashka import HorizontalRequest


class Answer(str, Enum):
    ALLOW = "Разрешаю"
    DENY = "Не разрешаю"
    NO_REPLY = "Отказ в ответе"


@dataclass
class CycleResult:
    request: VerticalRequest
    answer: Answer
    success: bool


def respond(request: VerticalRequest, action_allowed: bool = True,
            legitimacy: float = 1.0, threshold: float = 0.5) -> Answer:
    if legitimacy < threshold:
        return Answer.NO_REPLY
    return Answer.ALLOW if action_allowed else Answer.DENY


def cycle(
    civil: HorizontalRequest,
    asker: ArmyAgent,
    addressee: ArmyAgent,
    context: ArmyContext,
    action_allowed: bool = True,
    legitimacy: float = 1.0,
) -> CycleResult:
    req = transform(civil, asker, addressee, context)
    ans = respond(req, action_allowed, legitimacy)
    ok = ans == Answer.ALLOW and legitimacy >= 0.5
    return CycleResult(request=req, answer=ans, success=ok)
