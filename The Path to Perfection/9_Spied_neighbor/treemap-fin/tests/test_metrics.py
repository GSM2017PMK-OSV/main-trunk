from treemap.metrics import mean_ar, readability, weighted_ar
from treemap.model import Node
from treemap.squarified import squarify


def test_ar_positive():
    root = Node("root", children=[Node("a", 100), Node("b", 300), Node("c", 600)])
    squarify(root, (0, 0, 100, 100))
    assert mean_ar(root) >= 1.0
    assert weighted_ar(root) >= 1.0


def test_readability_range():
    root = Node("root", children=[Node("a", 100), Node("b", 300), Node("c", 600)])
    squarify(root, (0, 0, 100, 100))
    r = readability(root)
    assert 0.0 <= r <= 1.0
