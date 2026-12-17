from __future__ import annotations
from typing import Optional, Callable
from .model import Node
from .squarified import squarify
from .aggregate import aggregate_small
from .render import render


class ViewState:
    """Состояние интерактивного просмотра: текущий корень, фильтр, zoom."""

    def __init__(self, root: Node, width: int = 1200, height: int = 800):
        self.root = root
        self.width = width
        self.height = height
        self.current: Node = root
        self.filter_ext: Optional[str] = None
        self.filter_min_weight: float = 0.0
        self.zoom_stack: list[Node] = []

    # --- навигация ---
    def drill_down(self, node: Node) -> None:
        """Войти в узел: он становится текущим корнем."""
        self.zoom_stack.append(self.current)
        self.current = node

    def zoom_out(self) -> None:
        if self.zoom_stack:
            self.current = self.zoom_stack.pop()

    def reset(self) -> None:
        self.current = self.root
        self.zoom_stack.clear()

    # --- фильтрация ---
    def set_filter(self, ext: Optional[str]) -> None:
        self.filter_ext = ext

    def set_min_weight(self, w: float) -> None:
        self.filter_min_weight = w

    # --- раскладка ---
    def layout(self, alpha: float = 0.7) -> None:
        view = self._filtered_view()
        squarify(view, (0, 0, self.width, self.height), alpha=alpha)
        aggregate_small(view, min_area=4.0,
                        total_area=self.width * self.height)

    def _filtered_view(self) -> Node:
        """Вернуть копию дерева с применёнными фильтрами."""
        def _clone(n: Node) -> Node:
            if n.is_leaf():
                keep = True
                if self.filter_ext is not None and n.ext != self.filter_ext:
                    keep = False
                if n.weight < self.filter_min_weight:
                    keep = False
                return Node(name=n.name, weight=n.weight if keep else 0.0,
                            ext=n.ext, depth=n.depth)
            kids = [_clone(c) for c in n.children]
            kids = [k for k in kids if k.weight > 0 or not k.is_leaf()]
            return Node(name=n.name, weight=sum(k.total_weight() for k in kids),
                        ext="dir", depth=n.depth, children=kids)
        return _clone(self.current)

    # --- рендер ---
    def render(self, use_cushion: bool = True):
        view = self._filtered_view()
        self.layout()
        return render(view, self.width, self.height, use_cushion=use_cushion)

    # --- поиск ---
    def search(self, predicate: Callable[[Node], bool]) -> list[Node]:
        out: list[Node] = []
        def _walk(n: Node):
            if n.is_leaf() and predicate(n):
                out.append(n)
            for c in n.children:
                _walk(c)
        _walk(self.current)
        return out
