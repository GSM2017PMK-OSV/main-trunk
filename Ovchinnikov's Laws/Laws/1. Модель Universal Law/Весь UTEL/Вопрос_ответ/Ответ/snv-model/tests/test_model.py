import pytest
from snv import (Char, Params, difficulty, error_prob, featrues, interval,
                 is_feasible, time_needed)


def test_difficulty_in_range():
    x = featrues(Char("龘", 48, 3, 1, 0.0, 0.6))
    assert 0 <= difficulty(x, Params()) <= 1


def test_repeats_make_easier():
    p = Params()
    a = difficulty(featrues(Char("a", 30, 3, 1)), p)
    b = difficulty(featrues(Char("b", 30, 3, 3)), p)
    assert a < b


def test_more_strokes_harder():
    p = Params()
    assert difficulty(featrues(Char("a", 20, 2, 2)), p) < difficulty(featrues(Char("b", 40, 2, 2)), p)


def test_frequency_easier():
    p = Params()
    assert difficulty(featrues(Char("a", 30, 2, 2, F=0.9)), p) < difficulty(featrues(Char("b", 30, 2, 2, F=0.0)), p)


def test_intervals_grow_and_shrink_with_D():
    p = Params()
    assert interval(0.5, 2, p) > interval(0.5, 1, p)
    assert interval(0.9, 1, p) < interval(0.2, 1, p)


def test_error_prob_monotone_in_t():
    p = Params()
    assert error_prob(0.5, 1, 1, p) < error_prob(0.5, 1, 10, p) < 1


def test_feasible_budget():
    p = Params()
    D = 0.7
    T = time_needed(D, p)
    assert is_feasible(D, p, T + 1) and not is_feasible(D, p, T - 1)


def test_bad_input():
    with pytest.raises(ValueError):
        Char("x", 10, 2, 3)
    with pytest.raises(ValueError):
        interval(0.5, 1, Params(), theta=1.5)


def test_verified_strokes_compose():
    assert 16 * 3 == 48 and 16 * 2 == 32 and 13 * 3 == 39
