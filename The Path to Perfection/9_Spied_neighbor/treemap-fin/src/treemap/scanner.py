from __future__ import annotations
import os
from typing import Optional
from .model import Node


def scan_path(root_path: str, max_depth: int = 8,
              follow_symlinks: bool = False) -> Node:
    """Обойти реальную ФС и построить дерево Node.

    - Симлинки не разворачиваются (защита от циклов).
    - Ошибки доступа игнорируются, узел помечается ext='noaccess'.
    - Глубина ограничена max_depth.
    """
    root_path = os.path.abspath(root_path)

    def _scan(path: str, depth: int) -> Node:
        name = os.path.basename(path) or path
        try:
            st = os.lstat(path)
        except OSError:
            return Node(name=name, weight=0.0, ext="noaccess", depth=depth)

        # симлинк — считаем листом
        if os.path.islink(path) and not follow_symlinks:
            return Node(name=name, weight=st.st_size, ext="link", depth=depth)

        if os.path.isdir(path) and depth < max_depth:
            children = []
            try:
                entries = list(os.scandir(path))
            except OSError:
                return Node(name=name, weight=0.0, ext="noaccess", depth=depth)
            for e in entries:
                children.append(_scan(e.path, depth + 1))
            total = sum(c.total_weight() for c in children)
            node = Node(name=name, weight=total, ext="dir", depth=depth,
                        children=children)
            return node

        # файл
        ext = os.path.splitext(name)[1].lower() or ""
        return Node(name=name, weight=st.st_size, ext=ext, depth=depth)

    return _scan(root_path, 0)


def scan_to_tree(root_path: str, max_depth: int = 8) -> Node:
    """Алиас для удобства."""
    return scan_path(root_path, max_depth=max_depth)
