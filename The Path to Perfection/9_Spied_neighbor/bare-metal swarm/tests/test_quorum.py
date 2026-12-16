import pytest

from swarm.quorum import bft_quorum, compromise_probability, chernoff_bound


def test_bft_quorum_small():
    assert bft_quorum(3) == 3
    assert bft_quorum(4) == 3


def test_bft_quorum_large():
    n = 10000
    q = bft_quorum(n)
    assert q == (2 * n) // 3 + 1


def test_compromise_probability_small():
    p = compromise_probability(100, 0.01)
    assert 0.0 <= p <= 1e-6


def test_compromise_probability_zero():
    assert compromise_probability(10, 0.0) == 0.0


def test_compromise_probability_one():
    assert compromise_probability(10, 1.0) == 1.0


def test_chernoff_bound_below_one():
    p = chernoff_bound(1000, 0.01)
    assert 0.0 <= p <= 1.0


def test_chernoff_above_threshold():
    assert chernoff_bound(1000, 0.5) == 1.0
