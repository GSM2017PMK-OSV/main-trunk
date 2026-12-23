import json

from treemap.io_json import load, save
from treemap.model import Node
from treemap.squarified import squarify


def _tree():
    return Node(
        "root",
        children=[
            Node("a.mp4", 500, ".mp4"),
            Node("b.jpg", 300, ".jpg"),
            Node("c.txt", 200, ".txt"),
        ],
    )


def test_roundtrip(tmp_path):
    root = _tree()
    squarify(root, (0, 0, 100, 100))
    p = tmp_path / "layout.json"
    save(root, str(p), 100, 100)

    root2, w, h = load(str(p))
    assert (w, h) == (100, 100)
    assert root2.name == "root"
    assert len(root2.children) == 3
    for a, b in zip(root.children, root2.children):
        assert a.name == b.name
        assert abs(a.weight - b.weight) < 1e-9
        assert abs(a.x - b.x) < 1e-9
        assert abs(a.y - b.y) < 1e-9


def test_version_check(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"version": 999, "tree": {}}))
    try:
        load(str(p))
        assert False, "should raise"
    except ValueError:
        pass
