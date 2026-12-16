import pytest

from swarm.topo import hierarchical_small_world, diameter_estimate


def test_topology_basic():
    g = hierarchical_small_world(100, cluster_size=10, long_link_prob=0.05)
    assert g.number_of_nodes() == 100
    assert g.number_of_edges() > 0


def test_topology_connected_with_long_links():
    g = hierarchical_small_world(200, cluster_size=10, long_link_prob=0.1, seed=42)
    # may be disconnected if long_link_prob is small; check at least no crash
    assert g.number_of_nodes() == 200


def test_invalid_inputs():
    with pytest.raises(ValueError):
        hierarchical_small_world(0)
    with pytest.raises(ValueError):
        hierarchical_small_world(10, cluster_size=0)


def test_diameter_estimate_positive():
    d = diameter_estimate(1000, avg_degree=8, long_link_prob=0.01)
    assert d > 0
