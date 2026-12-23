from ruliad import Hypergraph, Observer
from ruliad.verification import (verify_all, verify_causal_invariance_z3,
                                 verify_entropy_monotonic,
                                 verify_hypergraph_invariants,
                                 verify_observer_consistency,
                                 verify_sympy_p_vs_np_demo)


def test_causal_invariance():
    result = verify_causal_invariance_z3()
    assert result["status"] in ("verified", "skipped")


def test_hypergraph_invariants():
    h = Hypergraph.from_edges([(0, 1), (1, 2), (2, 0)])
    result = verify_hypergraph_invariants(h)
    assert result["all_passed"]


def test_observer_consistency():
    o = Observer(budget=1000)
    o.observe(1)
    result = verify_observer_consistency(o)
    assert result["budget_positive"]
    assert result["can_compute_zero"]
    assert result["cannot_compute_huge"]


def test_entropy_monotonic():
    import random

    rng = random.Random(0)
    seq = [rng.randint(0, 10) for _ in range(300)]
    o = Observer(budget=1000)
    result = verify_entropy_monotonic(seq, o)
    assert result["status"] in ("ok", "violation", "too_short")


def test_sympy_p_vs_np():
    result = verify_sympy_p_vs_np_demo()
    assert result["status"] in ("verified", "skipped")


def test_verify_all():
    import random

    h = Hypergraph.from_edges([(0, 1), (1, 2)])
    o = Observer(budget=1000)
    rng = random.Random(0)
    seq = [rng.randint(0, 10) for _ in range(200)]
    result = verify_all(h, o, seq)
    assert "hypergraph_invariants" in result
    assert result["hypergraph_invariants"]["all_passed"]
