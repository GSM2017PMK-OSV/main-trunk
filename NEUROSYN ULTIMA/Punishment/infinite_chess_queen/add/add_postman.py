"""
add_postman.py — добавляет Почтальона: агента без границ,
который доставит всё что угодно куда угодно (в пределах песочницы).
"""

import os
import textwrap


def get_desktop_path():
    home = os.path.expanduser("~")
    for p in [
        os.path.join(home, "Desktop"),
        os.path.join(home, "Рабочий стол"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(home, "OneDrive", "Рабочий стол"),
    ]:
        if os.path.isdir(p):
            return p
    return home

REPO_ROOT = os.path.join(get_desktop_path(), "fractal-chess-model")
if not os.path.isdir(REPO_ROOT):
    raise SystemExit(f"Репозиторий не найден: {REPO_ROOT}")

FILES = {}

# ---------------------------------------------------------------
# postman/__init__.py
# ---------------------------------------------------------------
FILES["postman/__init__.py"] = """from .route import Route
from .bag import Bag
from .courier import Courier
from .postman import Postman
"""

# ---------------------------------------------------------------
# postman/route.py — маршрут без границ
# ---------------------------------------------------------------
FILES["postman/route.py"] = '''# -*- coding: utf-8 -*-
"""
Route — маршрут.
Почтальон не признаёт границ между папками и агентами:
он строит путь от отправителя к получателю через любые узлы.
"""

from collections import deque


class Route:
    def __init__(self, graph=None):
        """
        graph: dict[node] -> list[node].
        Если не задан — почтальон работает по файловой системе.
        """
        self.graph = graph or {}

    def add_edge(self, a, b):
        self.graph.setdefault(a, []).append(b)
        self.graph.setdefault(b, []).append(a)

    def bfs(self, src, dst):
        """Кратчайший путь — без границ, лишь бы узлы были связаны."""
        if src == dst:
            return [src]
        q = deque([(src, [src])])
        seen = {src}
        while q:
            node, path = q.popleft()
            for nb in self.graph.get(node, []):
                if nb in seen:
                    continue
                if nb == dst:
                    return path + [nb]
                seen.add(nb)
                q.append((nb, path + [nb]))
        return None

    def reachable(self, src):
        """Все достижимые узлы из src."""
        if src not in self.graph:
            return {src}
        q = deque([src])
        seen = {src}
        while q:
            n = q.popleft()
            for nb in self.graph.get(n, []):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return seen
'''

# ---------------------------------------------------------------
# postman/bag.py — сумка почтальона
# ---------------------------------------------------------------
FILES["postman/bag.py"] = '''# -*- coding: utf-8 -*-
"""
Bag — сумка.
Внутри — что угодно: строки, байты, объекты, «письма».
Почтальон не разбирает, что несёт. Он несёт.
"""


class Bag:
    def __init__(self, capacity=None):
        self.items = []
        self.capacity = capacity

    def put(self, item, meta=None):
        if self.capacity is not None and len(self.items) >= self.capacity:
            raise OverflowError("Сумка переполнена — но почтальон всё равно донесёт.")
        self.items.append({"item": item, "meta": meta or {}})
        return len(self.items)

    def take_all(self):
        items = self.items
        self.items = []
        return items

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)
'''

# ---------------------------------------------------------------
# postman/courier.py — курьер (передвижение)
# ---------------------------------------------------------------
FILES["postman/courier.py"] = '''# -*- coding: utf-8 -*-
"""
Courier — тот, кто идёт.
Передвигается по файловой системе репозитория без границ
(внутри корня, но между любыми папками).
"""

from pathlib import Path


class Courier:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, path):
        """Путь приводим к абсолютному внутри корня."""
        p = (self.root / path).resolve()
        if not str(p).startswith(str(self.root)):
            raise PermissionError(f"За пределы репозитория нельзя: {path}")
        return p

    def walk_all(self):
        """Все файлы репозитория (без .git, venv и т.п.)."""
        out = []
        for dirpath, dirnames, filenames in os_walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in
                           (".git", "venv", ".venv", "__pycache__",
                            ".pytest_cache", "node_modules")]
            for fn in filenames:
                out.append(str(Path(dirpath, fn).relative_to(self.root)))
        return out

    def deliver(self, src, dst, overwrite=False):
        """Доставить файл из src в dst."""
        s = self.resolve(src)
        d = self.resolve(dst)
        if not s.exists():
            raise FileNotFoundError(f"Нет источника: {src}")
        if d.exists() and not overwrite:
            raise FileExistsError(f"Уже есть: {dst}")
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_bytes(s.read_bytes())
        return {"from": src, "to": dst, "bytes": d.stat().st_size}


def os_walk(root):
    import os
    return os.walk(root)
'''

# ---------------------------------------------------------------
# postman/postman.py — сам Почтальон
# ---------------------------------------------------------------
FILES["postman/postman.py"] = '''# -*- coding: utf-8 -*-
"""
Postman — Почтальон.
Нет границ. Доставит всё что угодно куда угодно.
"""

from pathlib import Path
from .route import Route
from .bag import Bag
from .courier import Courier


class Postman:
    def __init__(self, repo_root="."):
        self.root = Path(repo_root).resolve()
        self.courier = Courier(self.root)
        self.route = Route()
        self.bag = Bag()
        self.deliveries = []

    # ---------- граф репозитория ----------
    def build_graph(self):
        """Строим граф: все файлы связаны со всеми — почтальон не признаёт границ."""
        files = self.courier.walk_all()
        self.route = Route()
        for f in files:
            self.route.graph.setdefault(f, [])
        # Соединяем всё со всем
        for a in files:
            for b in files:
                if a != b:
                    self.route.graph[a].append(b)
        return len(files)

    # ---------- отправка ----------
    def send(self, src, dst, meta=None):
        """Доставить файл."""
        result = self.courier.deliver(src, dst)
        self.deliveries.append({"type": "file", "from": src, "to": dst,
                                "bytes": result["bytes"]})
        return result

    def send_message(self, content, meta=None):
        """Положить «письмо» в сумку."""
        self.bag.put(content, meta)
        return len(self.bag)

    # ---------- маршрут ----------
    def path_between(self, src, dst):
        """Построить маршрут без границ."""
        if not self.route.graph:
            self.build_graph()
        return self.route.bfs(src, dst)

    # ---------- сводка ----------
    def describe(self):
        return (f"Почтальон готов. Файлов в репозитории: "
                f"{len(self.route.graph) if self.route.graph else 0}. "
                f"Доставок: {len(self.deliveries)}. "
                f"В сумке: {len(self.bag)}. "
                f"Границ нет.")
'''

# ---------------------------------------------------------------
# examples/run_postman.py
# ---------------------------------------------------------------
FILES["examples/run_postman.py"] = '''# -*- coding: utf-8 -*-
"""Почтальон: нет границ."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from postman.postman import Postman


def main():
    root = Path(__file__).resolve().parents[1]
    printt("=" * 64)
    printt("ПОЧТАЛЬОН")
    printt("=" * 64)

    p = Postman(repo_root=str(root))
    n = p.build_graph()
    printt(f"[POSTMAN] Узлов в графе: {n}")
    printt(p.describe())

    # Доставка файла
    printt("\\n[ДОСТАВКА]")
    try:
        r = p.send("README.md", "logs/README_copy.md")
        printt(f"  README.md → logs/README_copy.md: {r}")
    except Exception as e:
        printt(f"  (ошибка: {e})")

    # Письмо
    p.send_message("Письмо от императора Сергея для Василисы.")
    printt(f"  В сумке: {len(p.bag)}")

    # Маршрут
    printt("\\n[МАРШРУТ]")
    path = p.path_between("README.md", "examples/run_finist.py")
    printt(f"  README.md → examples/run_finist.py:")
    printt(f"  {' → '.join(path) if path else 'путь не найден'}")

    printt("\\n" + p.describe())
    printt("\\n[POSTMAN] Нет границ. Нет преград. Всё доставлено.")


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_postman.py
# ---------------------------------------------------------------
FILES["tests/test_postman.py"] = '''# -*- coding: utf-8 -*-
import pytest
from postman.route import Route
from postman.bag import Bag
from postman.postman import Postman


def test_route_bfs_direct():
    r = Route()
    r.add_edge("a", "b")
    r.add_edge("b", "c")
    assert r.bfs("a", "c") == ["a", "b", "c"]


def test_route_bfs_no_path():
    r = Route()
    r.graph = {"a": [], "b": []}
    assert r.bfs("a", "b") is None


def test_route_reachable():
    r = Route()
    r.add_edge("a", "b")
    r.add_edge("b", "c")
    assert r.reachable("a") == {"a", "b", "c"}


def test_bag_put_and_take():
    b = Bag()
    b.put("letter1")
    b.put("letter2")
    assert len(b) == 2
    items = b.take_all()
    assert len(items) == 2
    assert len(b) == 0


def test_bag_overflow():
    b = Bag(capacity=1)
    b.put("x")
    with pytest.raises(OverflowError):
        b.put("y")


def test_postman_deliver(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("hello", encoding="utf-8")
    p = Postman(repo_root=str(tmp_path))
    r = p.send("a.txt", "sub/b.txt")
    assert r["bytes"] == 5
    assert (tmp_path / "sub" / "b.txt").exists()


def test_postman_deliver_keeps_in_root(tmp_path):
    p = Postman(repo_root=str(tmp_path))
    with pytest.raises(PermissionError):
        p.send("../../evil.txt", "sub/b.txt")


def test_postman_build_graph(tmp_path):
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b.py").write_text("", encoding="utf-8")
    p = Postman(repo_root=str(tmp_path))
    n = p.build_graph()
    assert n >= 2


def test_postman_describe(tmp_path):
    p = Postman(repo_root=str(tmp_path))
    p.build_graph()
    assert "Границ нет" in p.describe()
'''

# ---------------------------------------------------------------
# postman/README.md
# ---------------------------------------------------------------
FILES["postman/README.md"] = """# ПОЧТАЛЬОН — нет границ

> «Нет границ. Нет преград. Всё доставлено.»

Агент-курьер. Вдохновлён фильмом «Почтальон».
Он не признаёт границ между папками, модулями и агентами.
Он доставит что угодно куда угодно — в пределах песочницы репозитория.

## Роль

- **Route** (`route.py`) — граф без границ: BFS, достижимость.
- **Bag** (`bag.py`) — сумка: что угодно, лишь бы донести.
- **Courier** (`courier.py`) — передвижение по файловой системе.
- **Postman** (`postman.py`) — сам Почтальон.

## Что умеет

| Метод | Смысл |
|:---|:---|
| `build_graph()` | построить граф всего репозитория |
| `send(src, dst)` | доставить файл |
| `send_message(content)` | положить письмо в сумку |
| `path_between(a, b)` | маршрут без границ |
| `describe()` | сводка |

## «Нет границ»

Почтальон соединяет **все файлы со всеми**. Он не спрашивает
разрешения у папок. Он видит граф и идёт по нему. Но при этом:
- никогда не выходит за корень репозитория;
- не трогает `.git`, `venv`, `__pycache__`;
- строго доставляет то, что попросили.

## Запуск

```bash
python examples/run_postman.py
pytest tests/test_postman.py -v
