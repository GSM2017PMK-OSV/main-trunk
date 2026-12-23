from treemap.interactive import ViewState
from treemap.model import Node


def _tree():
    return Node(
        "root",
        children=[
            Node("a.mp4", 500, ".mp4"),
            Node("b.jpg", 300, ".jpg"),
            Node("c.txt", 200, ".txt"),
        ],
    )


def test_drill_down_zoom_out():
    st = ViewState(_tree(), 400, 300)
    assert st.current.name == "root"
    a = st.current.children[0]
    st.drill_down(a)
    assert st.current.name == "a.mp4"
    st.zoom_out()
    assert st.current.name == "root"


def test_filter_ext():
    st = ViewState(_tree(), 400, 300)
    st.set_filter(".mp4")
    view = st._filtered_view()
    leaves = [l for l in view.leaves() if l.weight > 0]
    assert all(l.ext == ".mp4" for l in leaves)


def test_layout_produces_positive_areas():
    st = ViewState(_tree(), 400, 300)
    st.layout()
    view = st._filtered_view()
    for l in view.leaves():
        if l.weight > 0:
            assert l.w > 0 and l.h > 0
