"""Тесты бетонного модуля"""

import pytest

from src.construction.concrete_factory import ConcreteFactory
from src.construction.concrete_pouring import ConcretePouring
from src.construction.recipe_book import RECIPES


def test_factory_calc_m300():
    f = ConcreteFactory("M300")
    r = f.calculate(10)
    assert r["cement_kg"] == 3500.0
    assert r["sand_kg"] == 7000.0
    assert r["gravel_kg"] == 14000.0
    assert r["water_l"] == 1750.0


def test_factory_invalid_grade():
    with pytest.raises(ValueError):
        ConcreteFactory("M999")


def test_instructions_not_empty():
    f = ConcreteFactory("M200")
    assert len(f.step_by_step_instructions()) >= 5
    assert len(f.safety_rules()) >= 4


def test_pouring_full_plan():
    p = ConcretePouring(20)
    plan = p.full_plan()
    assert plan["volume_m3"] == 20
    assert len(plan["pour"]) >= 3
    assert len(plan["cure"]) >= 4


def test_recipe_book_complete():
    for grade, r in RECIPES.items():
        assert {"cement", "sand", "gravel", "water_ratio", "cement_per_m3"} <= set(r)
