"""Совместные тесты: проверяют контракт между репозиториями."""

import pytest
from mashka import CivilAgent, AbsurdAction, CivilContext, HorizontalRequest
from army import ArmyAgent, ArmyContext, transform
from army.bridge import route, Environment


def _civil():
    return HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )


def test_contract_civil_to_army():
    """Гражданский объект трансформируется в армейский."""
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    v = transform(c, p, s, ArmyContext())
    assert "Разрешите" in v.utterance
    assert "Можно" not in v.utterance


def test_contract_abduce_involution():
    """Δ⁻¹ ∘ Δ = id (на уровне имён)."""
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    v = transform(c, p, s, ArmyContext())
    # абсурд «Машку за ляжку» снят до «взять предмет»
    assert "взять предмет" in v.utterance


def test_environment_routing():
    """Маршрутизация: где гражданское, где армейское."""
    c = _civil()
    civil_out = route(c, Environment.CIVIL)
    assert civil_out == "Можно Машку за ляжку?"

    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    army_out = route(c, Environment.ARMY, p, s, ArmyContext())
    assert "Разрешите нам выполнить" in army_out
    assert "Машку" not in army_out
