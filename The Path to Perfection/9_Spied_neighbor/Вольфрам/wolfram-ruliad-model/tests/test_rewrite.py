from ruliad.hypergraph import Hypergraph
from ruliad.rewrite import RewriteRule, MultiwaySystem


def test_rule_apply():
    rule = RewriteRule.from_pairs([((0, 1), (1, 2))], name="test")
    h = Hypergraph.from_edges([(0, 1)])
    # после применения должно появиться ребро (1,2)
    assert (1, 2) in [tuple(sorted(e)) for e in rule.apply(h).edges]


def test_multiway_step_count():
    rule = RewriteRule.from_pairs([((0, 1), (1, 2))])
    h = Hypergraph.from_edges([(0, 1), (2, 3)])
    sys = MultiwaySystem(rule)
    successors = sys.step(h)
    assert isinstance(successors, list)


def test_history_terminates():
    rule = RewriteRule.from_pairs([((0, 1), (1, 2))])
    h = Hypergraph.from_edges([(0, 1)])
    sys = MultiwaySystem(rule, max_states=50)
    history = list(sys.history(h, depth=3))
    assert len(history) <= 50
