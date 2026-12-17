from treemap.model import Node
from treemap.squarified import squarify
from treemap.aggregate import aggregate_small


def test_small_collapsed():
    root = Node("root", children=[Node(f"f{i}", 1) for i in range(100)] + [Node("big", 10000)])
    squarify(root, (0, 0, 100, 100))
    aggregate_small(root, min_area=4.0, total_area=10000)
    assert any("прочее" in c.name for c in root.children)


def test_weight_preserved():
    root = Node("root", children=[Node(f"f{i}", 1) for i in range(50)] + [Node("big", 1000)])
    before = root.total_weight()
    aggregate_small(root, min_area=4.0, total_area=10000)
    assert abs(root.total_weight() - before) < 1e-9
