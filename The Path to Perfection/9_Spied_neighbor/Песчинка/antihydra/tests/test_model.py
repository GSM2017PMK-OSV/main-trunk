"""
Тесты для ядра модели Antihydra.
"""
import pytest
from src.model import AntihydraModel

def test_initial_state():
    """Проверка начального состояния."""
    model = AntihydraModel(n0=8, c0=0)
    assert model.n == 8
    assert model.c == 0

def test_first_step_even():
    """Первый шаг (8 -> 12, c=2)."""
    model = AntihydraModel(n0=8, c0=0)
    model.step()
    assert model.n == 12
    assert model.c == 2

def test_second_step_even():
    """Второй шаг (12 -> 18, c=4)."""
    model = AntihydraModel(n0=8, c0=0)
    model.step()
    model.step()
    assert model.n == 18
    assert model.c == 4

def test_odd_step():
    """Нечётный шаг (n=3 -> (9-1)/2=4, c=-1)."""
    model = AntihydraModel(n0=3, c0=0)
    model.step()
    assert model.n == 4
    assert model.c == -1

def test_no_halt_in_100_steps():
    """Проверка, что за 100 шагов c не достигает -1."""
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    assert model.c != -1, "Счётчик достиг -1 (остановка)!"
