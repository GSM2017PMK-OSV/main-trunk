"""
Тесты для инварианта Архимеда.
"""
import pytest
from src.invariant import archimedes_invariant, check_invariant_growth
from src.model import AntihydraModel

def test_invariant_initial():
    """I(8, 0) = 0 + 3 = 3."""
    assert archimedes_invariant(8, 0) == 3

def test_invariant_even_growth():
    """Чётный шаг увеличивает I."""
    I1 = archimedes_invariant(8, 0)
    I2 = archimedes_invariant(12, 2)
    assert I2 > I1

def test_invariant_odd_growth():
    """Нечётный шаг (n=3) может убывать (c=-1)."""
    I1 = archimedes_invariant(3, 0)
    I2 = archimedes_invariant(4, -1)
    # I(3,0) = 0 + 1 = 1; I(4,-1) = -1 + 2 = 1; не убывает
    assert I2 >= I1

def test_no_violations_100_steps():
    """Проверка отсутствия нарушений инварианта за 100 шагов."""
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    n_seq = [s[0] for s in model.history]
    c_seq = [s[1] for s in model.history]
    violations = check_invariant_growth(n_seq, c_seq)
    assert len(violations) == 0, f"Нарушения: {violations}"
