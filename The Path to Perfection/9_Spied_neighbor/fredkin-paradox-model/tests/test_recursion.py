import pytest

from fredkin.recursion import KleinRecursion, BudgetRecursion


def test_budget_max_levels():
    br = BudgetRecursion(budget=0.5, tau=0.1)
    assert br.max_levels() == 5


def test_budget_validation():
    with pytest.raises(ValueError):
        BudgetRecursion(budget=0.0, tau=0.1)


def test_klein_recursion_levels():
    rec = KleinRecursion(10.0, 9.9, 1.0, tau=0.05, budget=0.5, max_levels=5)
    levels = rec.solve()
    assert len(levels) > 0
    assert all(l.tau > 0 for l in levels)
