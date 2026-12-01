"""
add_kraken.py — добавляет Глубинного Кракена (Jules Verne, Nautilus)
в репозиторий fractal-chess-model
"""

import os
import textwrap
from datetime import datetime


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
# kraken/__init__.py
# ---------------------------------------------------------------
FILES["kraken/__init__.py"] = """from .abyss import Abyss
from .tentacles import Tentacle
from .kraken import Kraken
from .nautilus import Nautilus
"""

# ---------------------------------------------------------------
# kraken/abyss.py — бездна (граф репозитория + память)
# ---------------------------------------------------------------
FILES["kraken/abyss.py"] = '''# -*- coding: utf-8 -*-
"""
Abyss — глубинная память Кракена.
Строит граф зависимостей репозитория (узлы = файлы, рёбра = импорты),
хранит эмбеддинги узлов.
"""

import os
import re
import math
import json
import hashlib
from pathlib import Path


IMPORT_RE = re.compile(r"^\\s*(?:from|import)\\s+([\\w\\.]+)", re.MULTILINE)


class Abyss:
    def __init__(self, root, manifest=None):
        self.root = Path(root).resolve()
        self.nodes = {}          # rel_path -> {"hash":..., "imports":[...], "size":...}
        self.edges = {}          # rel_path -> [rel_path, ...]
        self.embeddings = {}     # rel_path -> [float, ...]
        self.manifest = manifest or {}

    # ---------- сканирование ----------
    def scan(self):
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in
                           (".git", "venv", ".venv", "__pycache__",
                            ".pytest_cache", "node_modules")]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                full = Path(dirpath) / fn
                rel = str(full.relative_to(self.root)).replace("\\\\", "/")
                try:
                    text = full.read_text(encoding="utf-8")
                except Exception:
                    continue
                imports = IMPORT_RE.findall(text)
                self.nodes[rel] = {
                    "hash": hashlib.md5(text.encode()).hexdigest(),
                    "imports": imports,
                    "size": len(text),
                }
        self._build_edges()
        return self

    def _build_edges(self):
        by_module = {}
        for rel in self.nodes:
            mod = rel[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            by_module[mod] = rel

        self.edges = {rel: [] for rel in self.nodes}
        for rel, info in self.nodes.items():
            for imp in info["imports"]:
                for mod, target in by_module.items():
                    if imp == mod or imp.startswith(mod + "."):
                        if target != rel:
                            self.edges[rel].append(target)
                        break

    # ---------- эмбеддинги ----------
    def _embed(self, rel):
        """Хэшированный эмбеддинг узла — стабильный между запусками."""
        h = int(self.nodes[rel]["hash"][:8], 16)
        rng = __import__("random").Random(h)
        vec = [rng.uniform(-1, 1) for _ in range(16)]
        n = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / n for x in vec]

    def embed_all(self):
        for rel in self.nodes:
            self.embeddings[rel] = self._embed(rel)
        return self

    def nearest(self, rel, k=3):
        v = self.embeddings[rel]
        scored = []
        for other, vec in self.embeddings.items():
            if other == rel:
                continue
            sim = sum(a * b for a, b in zip(v, vec))
            scored.append((sim, other))
        scored.sort(reverse=True)
        return scored[:k]

    # ---------- сериализация ----------
    def save(self, path):
        data = {
            "nodes": self.nodes,
            "edges": self.edges,
            "embeddings": self.embeddings,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path, root):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        a = cls(root)
        a.nodes = data["nodes"]
        a.edges = data["edges"]
        a.embeddings = data["embeddings"]
        return a

    def stats(self):
        return {
            "nodes": len(self.nodes),
            "edges": sum(len(v) for v in self.edges.values()),
            "avg_degree": (
                sum(len(v) for v in self.edges.values()) / max(1, len(self.nodes))
            ),
        }
'''

# ---------------------------------------------------------------
# kraken/tentacles.py — щупальца (параллельное исследование)
# ---------------------------------------------------------------
FILES["kraken/tentacles.py"] = '''# -*- coding: utf-8 -*-
"""
Tentacle — щупальце Кракена.
Обходит граф зависимостей случайным блужданием, собирает сигналы.
"""

import random


class Tentacle:
    def __init__(self, abyss, length=6, seed=None):
        self.abyss = abyss
        self.length = length
        self.rng = random.Random(seed)

    def reach(self, start):
        """Случайное блуждание по графу: возвращает путь."""
        if start not in self.abyss.edges:
            return [start]
        path = [start]
        cur = start
        for _ in range(self.length - 1):
            neighbors = self.abyss.edges.get(cur, [])
            if not neighbors:
                break
            cur = self.rng.choice(neighbors)
            if cur in path:
                break
            path.append(cur)
        return path

    def feel(self, start):
        """Сигнал: длина пути + средняя близость эмбеддингов."""
        path = self.reach(start)
        sims = []
        for a, b in zip(path, path[1:]):
            va, vb = self.abyss.embeddings.get(a), self.abyss.embeddings.get(b)
            if va and vb:
                sims.append(sum(x * y for x, y in zip(va, vb)))
        signal = len(path) / self.length
        if sims:
            signal += sum(sims) / len(sims)
        return {"path": path, "signal": signal}
'''

# ---------------------------------------------------------------
# kraken/nautilus.py — «Наутилус» (политика)
# ---------------------------------------------------------------
FILES["kraken/nautilus.py"] = '''# -*- coding: utf-8 -*-
"""
Nautilus — сердце и разум Кракена.
Политика: softmax по сигналам щупалец, память — бездна.
"""

import math
import random


class Nautilus:
    def __init__(self, actions=("DIVE", "ASCEND", "GRAB", "HIDE", "GLOW"), seed=7):
        self.actions = list(actions)
        self.Q = {}                 # (state_key, action) -> value
        self.alpha = 0.2
        self.gamma = 0.9
        self.rng = random.Random(seed)

    def state_key(self, signals):
        """Сжимаем сигналы щупалец в ключ."""
        if not signals:
            return "empty"
        avg = sum(s["signal"] for s in signals) / len(signals)
        bucket = int(min(9, max(0, avg * 10)))
        return f"b{bucket}"

    def policy(self, state_key):
        qs = {a: self.Q.get((state_key, a), 0.0) for a in self.actions}
        mx = max(qs.values())
        exp = {a: math.exp(v - mx) for a, v in qs.items()}
        z = sum(exp.values())
        return {a: exp[a] / z for a in self.actions}

    def act(self, state_key):
        p = self.policy(state_key)
        r = self.rng.random()
        acc = 0.0
        for a, pr in p.items():
            acc += pr
            if r <= acc:
                return a
        return self.actions[-1]

    def learn(self, s, a, r, s2):
        cur = self.Q.get((s, a), 0.0)
        best_next = max(self.Q.get((s2, x), 0.0) for x in self.actions)
        self.Q[(s, a)] = cur + self.alpha * (r + self.gamma * best_next - cur)
'''

# ---------------------------------------------------------------
# kraken/kraken.py — сам Кракен
# ---------------------------------------------------------------
FILES["kraken/kraken.py"] = '''# -*- coding: utf-8 -*-
"""
Kraken — глубинный агент.
Сканирует репозиторий как экосистему, выпускает щупальца,
учится на наградах, сохраняет карту бездны.
"""

from pathlib import Path
import random
from .abyss import Abyss
from .tentacles import Tentacle
from .nautilus import Nautilus


class Kraken:
    def __init__(self, repo_root=".", n_tentacles=4, length=6, seed=7):
        self.root = Path(repo_root).resolve()
        self.abyss = Abyss(self.root).scan().embed_all()
        self.tentacles = [Tentacle(self.abyss, length, seed + i)
                          for i in range(n_tentacles)]
        self.nautilus = Nautilus(seed=seed)
        self.episodes = 0
        self.hunts = 0
        self.rng = random.Random(seed)

    # ---------- охота ----------
    def hunt(self, target=None):
        nodes = list(self.abyss.nodes.keys())
        if not nodes:
            return {"state": "empty", "action": None, "signals": [], "reward": 0.0}
        target = target or self.rng.choice(nodes)

        signals = []
        for tent in self.tentacles:
            signals.append(tent.feel(target))

        state = self.nautilus.state_key(signals)
        action = self.nautilus.act(state)

        reward = self._apply(action, target, signals)
        self.hunts += 1
        return {"state": state, "action": action, "signals": signals,
                "reward": reward, "target": target}

    def _apply(self, action, target, signals):
        avg = sum(s["signal"] for s in signals) / len(signals) if signals else 0.0
        if action == "GRAB":
            return 1.0 if avg > 0.6 else -0.3
        if action == "GLOW":
            return 0.2 + avg * 0.3
        if action == "DIVE":
            return 0.1
        if action == "ASCEND":
            return -0.05
        if action == "HIDE":
            return 0.0
        return 0.0

    def train(self, episodes=200, save_path=None):
        for _ in range(episodes):
            r = self.hunt()
            if r["action"] is None:
                break
            s2 = r["state"]
            self.nautilus.learn(r["state"], r["action"], r["reward"], s2)
            self.episodes += 1
        if save_path:
            self.abyss.save(save_path)

    # ---------- разум ----------
    def describe(self):
        st = self.abyss.stats()
        return (f"Кракен пробудился. "
                f"Узлов: {st['nodes']}, рёбер: {st['edges']}, "
                f"средняя степень: {st['avg_degree']:.2f}. "
                f"Щупалец: {len(self.tentacles)}.")

    def bioluminescence(self):
        """Светящаяся карта: топ-5 узлов по эмбеддингу."""
        if not self.abyss.embeddings:
            return []
        scored = [(sum(abs(x) for x in v), k)
                  for k, v in self.abyss.embeddings.items()]
        scored.sort(reverse=True)
        return scored[:5]
'''

# ---------------------------------------------------------------
# examples/run_kraken.py
# ---------------------------------------------------------------
FILES["examples/run_kraken.py"] = '''# -*- coding: utf-8 -*-
"""Пробуждение Кракена."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from kraken.kraken import Kraken


def main():
    root = Path(__file__).resolve().parents[1]
    k = Kraken(repo_root=str(root), n_tentacles=4, length=6)
    printt("=" * 60)
    printt(k.describe())
    printt("=" * 60)

    printt("\\n[ABYSS] Биолюминесценция (топ-5 узлов):")
    for score, node in k.bioluminescence():
        printt(f"  ✦ {node}  (glow={score:.3f})")

    printt("\\n[KRAKEN] Охота (300 эпизодов)...")
    k.train(episodes=300, save_path=str(root / "kraken" / "abyss.json"))
    printt(f"[KRAKEN] Эпизодов: {k.episodes}, охот: {k.hunts}")

    printt("\\n[KRAKEN] Финальный бросок щупалец...")
    r = k.hunt()
    printt(f"  цель: {r['target']}")
    for s in r["signals"]:
        printt(f"  путь: {s['path']}  сигнал={s['signal']:.3f}")
    printt(f"  действие: {r['action']}, награда: {r['reward']}")
    printt("\\n[KRAKEN] Бездна приняла меня. Nautilus движется.")


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_kraken.py
# ---------------------------------------------------------------
FILES["tests/test_kraken.py"] = '''# -*- coding: utf-8 -*-
import json
from pathlib import Path
import pytest
from kraken.abyss import Abyss
from kraken.tentacles import Tentacle
from kraken.nautilus import Nautilus
from kraken.kraken import Kraken


@pytest.fixtrue
def mini_repo(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "a.py").write_text("import math\\n", encoding="utf-8")
    (tmp_path / "pkg" / "b.py").write_text("from pkg import a\\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from pkg import b\\n", encoding="utf-8")
    return tmp_path


def test_abyss_scan(mini_repo):
    a = Abyss(mini_repo).scan()
    assert "pkg/a.py" in a.nodes
    assert a.stats()["nodes"] >= 3


def test_abyss_edges(mini_repo):
    a = Abyss(mini_repo).scan()
    assert "pkg/b.py" in a.edges
    assert any("a.py" in t for t in a.edges["pkg/b.py"])


def test_embedding_normalized(mini_repo):
    a = Abyss(mini_repo).scan().embed_all()
    v = a.embeddings["pkg/a.py"]
    norm = sum(x * x for x in v) ** 0.5
    assert 0.9 < norm < 1.1


def test_tentacle_reach(mini_repo):
    a = Abyss(mini_repo).scan().embed_all()
    t = Tentacle(a, length=3, seed=1)
    r = t.feel("pkg/b.py")
    assert 1 <= len(r["path"]) <= 3
    assert isinstance(r["signal"], float)


def test_nautilus_policy_sums_to_one():
    n = Nautilus()
    p = n.policy("b5")
    assert abs(sum(p.values()) - 1.0) < 1e-6


def test_nautilus_learn_updates_q():
    n = Nautilus()
    before = n.Q.get(("b5", "GRAB"), 0.0)
    n.learn("b5", "GRAB", 1.0, "b6")
    assert n.Q[("b5", "GRAB")] != before


def test_kraken_save_and_describe(mini_repo):
    k = Kraken(repo_root=str(mini_repo), n_tentacles=2)
    assert "Кракен" in k.describe()
    k.train(episodes=10, save_path=str(mini_repo / "kraken" / "abyss.json"))
    assert (mini_repo / "kraken" / "abyss.json").exists()
    data = json.loads((mini_repo / "kraken" / "abyss.json").read_text(encoding="utf-8"))
    assert "nodes" in data and "edges" in data
'''

# ---------------------------------------------------------------
# kraken/README.md
# ---------------------------------------------------------------
FILES["kraken/README.md"] = """# KRAKEN — глубинный агент Наутилуса

> «Nautilus движется. Бездна приняла меня.»

Жюль Верн в коде. Кракен — не одиночный хищник, а **экосистема**:
щупальца, граф зависимостей, биолюминесценция, бездна.

## Идея

- **Бездна (`abyss.py`)** — карта репозитория как граф: узлы = `.py`-файлы,
  рёбра = импорты. Каждый узел получает **эмбеддинг** (16-мерный вектор).
- **Щупальца (`tentacles.py`)** — случайные блуждания по графу.
  Каждое щупальце «прощупывает» окрестность цели и возвращает сигнал.
- **Наутилус (`nautilus.py`)** — разум: softmax-политика по 5 действиям
  `DIVE / ASCEND / GRAB / HIDE / GLOW`, Q-learning, память.
- **Кракен (`kraken.py`)** — собирает всё: сканирует, обучается, охотится,
  сохраняет карту бездны.

## Действия

| Действие | Смысл |
|:---|:---|
| `DIVE` | уйти вглубь графа |
| `ASCEND` | всплыть к корню |
| `GRAB` | схватить узел (награда за сильный сигнал) |
| `HIDE` | переждать (нулевая награда) |
| `GLOW` | биолюминесценция (награда за красоту) |

## Запуск

```bash
python examples/run_kraken.py
pytest tests/test_kraken.py -v
