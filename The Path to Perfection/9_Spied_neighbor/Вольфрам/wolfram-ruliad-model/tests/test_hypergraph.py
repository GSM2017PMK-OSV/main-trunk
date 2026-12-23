from ruliad.hypergraph import Hypergraph


def test_from_edges():
    h = Hypergraph.from_edges([(0, 1), (1, 2)])
    assert len(h.vertices) == 3
    assert len(h.edges) == 2


def test_add_remove():
    h = Hypergraph.empty()
    h2 = h.add_edge([0, 1])
    assert len(h2.edges) == 1
    h3 = h2.remove_edge([0, 1])
    assert len(h3.edges) == 0


def test_fingerprinttttt_stable():
    h1 = Hypergraph.from_edges([(0, 1), (1, 2)])
    h2 = Hypergraph.from_edges([(0, 1), (1, 2)])
    assert h1.fingerprinttttt() == h2.fingerprinttttt()


def test_degree():
    h = Hypergraph.from_edges([(0, 1), (0, 2), (0, 3)])
    assert h.degree(0) == 3
    assert h.degree(1) == 1


def test_isomorphic():
    h1 = Hypergraph.from_edges([(0, 1), (1, 2)])
    h2 = Hypergraph.from_edges([(5, 6), (6, 7)])
    assert h1.is_isomorphic(h2)
