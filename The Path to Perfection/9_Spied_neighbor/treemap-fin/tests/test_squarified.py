from treemap.model import Node
from treemap.squarified import squarify


def _mk():
    root = Node(
        "root",
        children=[
            Node("a.mp4", 500, ".mp4"),
            Node("b.jpg", 300, ".jpg"),
            Node("c.txt", 200, ".txt"),
        ],
    )
    return root


def test_areas_proportional():
    root = _mk()
    squarify(root, (0, 0, 100, 100))
    total = 10000
    tw = sum(c.weight for c in root.children)
    for c in root.children:
        expected = c.weight / tw * total
        assert abs(c.w * c.h - expected) < 1e-6


def test_children_inside_parent():
    root = _mk()
    squarify(root, (0, 0, 100, 100))
    for c in root.children:
        assert c.x >= -1e-9 and c.y >= -1e-9
        assert c.x + c.w <= 100 + 1e-9
        assert c.y + c.h <= 100 + 1e-9


def test_disjoint():
    root = _mk()
    squarify(root, (0, 0, 100, 100))
    cs = root.children
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            a, b = cs[i], cs[j]
            overlap_x = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
            overlap_y = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
            assert overlap_x <= 1e-6 or overlap_y <= 1e-6
