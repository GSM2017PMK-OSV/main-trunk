import pytest

from swarm.model import Node, SwarmConfig
from swarm.fitness import fitness, eviction_mask, auction


def test_fitness_positive_for_healthy_node():
    cfg = SwarmConfig()
    n = Node(id=0, tokens_per_sec=150.0, temp_c=60.0, errors=0, reputation=1.0)
    assert fitness(n, cfg) > 0


def test_fitness_penalizes_errors():
    cfg = SwarmConfig()
    good = Node(id=0, tokens_per_sec=150.0, temp_c=60.0, errors=0)
    bad = Node(id=1, tokens_per_sec=150.0, temp_c=60.0, errors=100)
    assert fitness(good, cfg) > fitness(bad, cfg)


def test_eviction_mask_empty_history():
    cfg = SwarmConfig(evict_window=5)
    n = Node(id=0)
    assert eviction_mask([n], cfg) == [False]


def test_auction_vickrey():
    winner, price = auction([(0, 10.0), (1, 5.0), (2, 3.0)])
    assert winner == 0
    assert price == 5.0


def test_auction_empty():
    winner, price = auction([])
    assert winner is None
    assert price == 0.0


def test_auction_below_reserve():
    winner, _ = auction([(0, 1.0)], reserve_price=5.0)
    assert winner is None
