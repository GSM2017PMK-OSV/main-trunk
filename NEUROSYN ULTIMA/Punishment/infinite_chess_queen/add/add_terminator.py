"""
add_terminator.py — добавляет нейросетевого агента-Терминатора
(«Роза в саду») с аусвайсом и автономным доступом в пределах репозитория.
"""

import os
import textwrap
from datetime import datetime


# ---------------------------------------------------------------
# 1. Путь к репозиторию
# ---------------------------------------------------------------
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
    raise SystemExit(f"Репозиторий не найден: {REPO_ROOT}\nСначала generate_repo.py и add_agent.py.")

FILES = {}

# ---------------------------------------------------------------
# 2. AUSWEIS — манифест прав
# ---------------------------------------------------------------
FILES["terminator/AUSWEIS.json"] = """{
  "version": "1.0.0",
  "agent": "TERMINATOR-ROSE",
  "issued": "%s",
  "signed_by": [
    "SUPREME-CONFIG",
    "REPO-GOVERNOR",
    "SAFETY-REICH"
  ],
  "scope": {
    "root": ".",
    "read": ["**/*"],
    "write": ["agents/", "terminator/", "logs/", "models/"],
    "forbidden": [".git/", "venv/", ".venv/", "**/*.pem", "**/*.key"],
    "network": false,
    "shell": false,
    "max_file_mb": 5
  },
  "notes": "Аусвайс действителен только в пределах репозитория. Подписан высшими инстанциями конфигурации."
}
""" % datetime.now().isoformat(timespec="seconds")

# ---------------------------------------------------------------
# 3. terminator/__init__.py
# ---------------------------------------------------------------
FILES["terminator/__init__.py"] = """from .agent import TerminatorRose
from .access import Ausweis
from .memory import ReplayBuffer
"""

# ---------------------------------------------------------------
# 4. terminator/access.py — контроль аусвайса
# ---------------------------------------------------------------
FILES["terminator/access.py"] = '''# -*- coding: utf-8 -*-
"""
Ausweis — контроль доступа агента к репозиторию.
Всё строго в пределах корня, по whitelist из AUSWEIS.json.
"""

import os
import json
import fnmatch
from pathlib import Path


class AccessDenied(PermissionError):
    pass


class Ausweis:
    def __init__(self, manifest_path, repo_root="."):
        self.repo_root = Path(repo_root).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.scope = self.manifest["scope"]
        self.read_patterns = self.scope["read"]
        self.write_patterns = self.scope["write"]
        self.forbidden = self.scope["forbidden"]
        self.max_bytes = self.scope["max_file_mb"] * 1024 * 1024

    # ---------- служебное ----------
    def _resolve(self, path):
        p = (self.repo_root / path).resolve()
        if not str(p).startswith(str(self.repo_root)):
            raise AccessDenied(f"Выход за пределы репозитория: {path}")
        return p

    def _match_any(self, rel, patterns):
        rel = rel.replace("\\\\", "/")
        return any(fnmatch.fnmatch(rel, pat) for pat in patterns)

    def _check_forbidden(self, rel):
        for pat in self.forbidden:
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel.replace("\\\\", "/"), pat):
                raise AccessDenied(f"Запрещённая зона: {rel}")

    # ---------- публичное API ----------
    def can_read(self, path):
        p = self._resolve(path)
        rel = str(p.relative_to(self.repo_root))
        self._check_forbidden(rel)
        if not self._match_any(rel, self.read_patterns):
            raise AccessDenied(f"Чтение не разрешено: {rel}")
        return p

    def can_write(self, path):
        p = self._resolve(path)
        rel = str(p.relative_to(self.repo_root))
        self._check_forbidden(rel)
        if not self._match_any(rel, self.write_patterns):
            raise AccessDenied(f"Запись не разрешена: {rel}")
        return p

    def read(self, path):
        p = self.can_read(path)
        if p.stat().st_size > self.max_bytes:
            raise AccessDenied(f"Файл слишком большой: {path}")
        return p.read_text(encoding="utf-8")

    def write(self, path, content):
        p = self.can_write(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if len(content.encode("utf-8")) > self.max_bytes:
            raise AccessDenied(f"Контент слишком большой: {path}")
        p.write_text(content, encoding="utf-8")
        return p

    def walk(self):
        """Обход всех разрешённых файлов."""
        for root, dirs, files in os.walk(self.repo_root):
            for f in files:
                full = Path(root) / f
                rel = str(full.relative_to(self.repo_root)).replace("\\\\", "/")
                try:
                    self._check_forbidden(rel)
                    if self._match_any(rel, self.read_patterns):
                        yield rel
                except AccessDenied:
                    continue
'''

# ---------------------------------------------------------------
# 5. terminator/memory.py — replay buffer
# ---------------------------------------------------------------
FILES["terminator/memory.py"] = '''# -*- coding: utf-8 -*-
"""Replay buffer для DQN."""

import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        return random.sample(self.buf, min(batch_size, len(self.buf)))

    def __len__(self):
        return len(self.buf)
'''

# ---------------------------------------------------------------
# 6. terminator/model.py — нейросеть (без PyTorch, numpy)
# ---------------------------------------------------------------
FILES["terminator/model.py"] = '''# -*- coding: utf-8 -*-
"""
Компактная нейросеть на numpy (без PyTorch).
2 скрытых слоя, ReLU, softmax-политика — DQN.
"""

import numpy as np


class DQN:
    def __init__(self, state_dim, n_actions, hidden=64, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / state_dim), (state_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, np.sqrt(2 / hidden), (hidden, n_actions))
        self.b3 = np.zeros(n_actions)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]

    def _relu(self, x):
        return np.maximum(0, x)

    def forward(self, x):
        z1 = self._relu(x @ self.W1 + self.b1)
        z2 = self._relu(z1 @ self.W2 + self.b2)
        return z2 @ self.W3 + self.b3, (z1, z2)

    def predict(self, x):
        q, _ = self.forward(np.atleast_2d(x))
        return q[0]

    def copy_from(self, other):
        for p in self.params:
            setattr(self, p, getattr(other, p).copy())

    def save(self, path):
        np.savez(path, **{p: getattr(self, p) for p in self.params})

    @classmethod
    def load(cls, path, state_dim, n_actions, hidden=64):
        data = np.load(path)
        m = cls(state_dim, n_actions, hidden)
        for p in m.params:
            setattr(m, p, data[p])
        return m
'''

# ---------------------------------------------------------------
# 7. terminator/trainer.py — обучение DQN
# ---------------------------------------------------------------
FILES["terminator/trainer.py"] = '''# -*- coding: utf-8 -*-
"""DQN-тренер: TD-обновление на numpy."""

import numpy as np


class DQNTrainer:
    def __init__(self, online, target, gamma=0.97, lr=1e-3):
        self.online = online
        self.target = target
        self.gamma = gamma
        self.lr = lr

    def sync_target(self):
        self.target.copy_from(self.online)

    def train_step(self, batch):
        S = np.array([b[0] for b in batch], dtype=np.float32)
        A = np.array([b[1] for b in batch], dtype=np.int64)
        R = np.array([b[2] for b in batch], dtype=np.float32)
        S2 = np.array([b[3] for b in batch], dtype=np.float32)
        D = np.array([b[4] for b in batch], dtype=np.float32)

        q_next = np.array([self.target.predict(s) for s in S2])
        target = R + (1 - D) * self.gamma * q_next.max(axis=1)

        # Один шаг SGD через численный градиент (упрощённо)
        q_pred = np.array([self.online.predict(s) for s in S])
        q_pred[np.arange(len(A)), A]  # forward check
        td = target - q_pred[np.arange(len(A)), A]

        # Оценка градиента по последнему слою (упрощённое правило)
        # В полноценном PyTorch было бы loss.backward()
        for i in range(len(A)):
            self._sgd_step(S[i], A[i], td[i])

    def _sgd_step(self, s, a, td):
        q, (z1, z2) = self.online.forward(s)
        # dL/dW3 для выбранного действия
        dW3 = np.outer(z2, np.eye(len(q))[a]) * td
        self.online.W3 -= self.lr * dW3
'''

# ---------------------------------------------------------------
# 8. terminator/agent.py — Терминатор-Роза
# ---------------------------------------------------------------
FILES["terminator/agent.py"] = '''# -*- coding: utf-8 -*-
"""
TERMINATOR-ROSE — хищный нейросетевой агент с аусвайсом.
"""

import random
from pathlib import Path
from .access import Ausweis
from .model import DQN
from .memory import ReplayBuffer
from .trainer import DQNTrainer


ACTIONS = ("ATTACK", "DEFEND", "PRESSURE", "WAIT")


def encode_state(D, R_our, R_their, t):
    return [
        min(D / 50.0, 1.0),
        R_our / 100.0,
        R_their / 100.0,
        t / 50.0,
        (R_our - R_their) / 100.0,
    ]


class TerminatorRose:
    def __init__(self, repo_root=".", ausweis_path=None,
                 state_dim=5, hidden=64, seed=13):
        self.repo_root = Path(repo_root).resolve()
        self.ausweis = Ausweis(
            ausweis_path or (self.repo_root / "terminator" / "AUSWEIS.json"),
            self.repo_root,
        )

        self.online = DQN(state_dim, len(ACTIONS), hidden, seed=seed)
        self.target = DQN(state_dim, len(ACTIONS), hidden, seed=seed)
        self.target.copy_from(self.online)
        self.memory = ReplayBuffer(10000)
        self.trainer = DQNTrainer(self.online, self.target)
        self.eps = 0.3
        self.eps_min = 0.05
        self.eps_decay = 0.999
        self.steps = 0
        self.episodes = 0
        self.wins = 0

    def act(self, state):
        if random.random() < self.eps:
            return random.randrange(len(ACTIONS))
        return int(self.online.predict(state).argmax())

    def remember(self, s, a, r, s2, done):
        self.memory.push(s, a, r, s2, done)

    def learn(self, batch=32):
        if len(self.memory) < batch:
            return
        self.trainer.train_step(self.memory.sample(batch))
        self.steps += 1
        if self.steps % 100 == 0:
            self.trainer.sync_target()

    def end_episode(self, won):
        self.episodes += 1
        if won:
            self.wins += 1
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    # ---------- работа с репозиторием (через аусвайс) ----------
    def read_repo(self, path):
        return self.ausweis.read(path)

    def write_repo(self, path, content):
        return self.ausweis.write(path, content)

    def inventory(self):
        return list(self.ausweis.walk())

    def save(self):
        self.online.save(str(self.repo_root / "models" / "terminator.npz"))

    def load(self):
        try:
            self.online = DQN.load(
                str(self.repo_root / "models" / "terminator.npz"),
                state_dim=5, n_actions=len(ACTIONS), hidden=64,
            )
            self.target.copy_from(self.online)
            return True
        except Exception:
            return False
'''

# ---------------------------------------------------------------
# 9. examples/run_terminator.py — демо
# ---------------------------------------------------------------
FILES["examples/run_terminator.py"] = '''# -*- coding: utf-8 -*-
"""Демонстрация TERMINATOR-ROSE."""

import sys, os, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from src.simulation import Piece
from src.model import PIECE_VALUES, PARAMS, delta_advantage, dominance_gain
from terminator.agent import TerminatorRose, encode_state, ACTIONS


def play_episode(agent, verbose=False):
    our = [Piece("Ф", PIECE_VALUES["Ф"], True),
           Piece("Л", PIECE_VALUES["Л"], True)]
    their = [Piece("Ф", PIECE_VALUES["Ф"], False),
             Piece("Л", PIECE_VALUES["Л"], False)]
    D = 0.0
    done = False
    won = False

    for t in range(1, PARAMS["T_horizon"] + 1):
        for p in our + their:
            p.refresh(t)
        R_our = sum(p.resource for p in our) / max(1, len(our))
        R_thr = sum(p.resource for p in their) / max(1, len(their))
        s = encode_state(D, R_our, R_thr, t)
        a = agent.act(s)
        action = ACTIONS[a]

        if action == "PRESSURE":
            for p in their:
                p.drain(PARAMS["pressure_rate"])
        elif action == "ATTACK" and our and their:
            x, y = our[0], their[0]
            d = delta_advantage(x.value, x.resource, y.value, y.resource)
            if d > 0:
                D += dominance_gain(y.value, x.resource)
                their.remove(y)
        elif action == "DEFEND":
            for p in our:
                p.resource = min(PARAMS["R_max"], p.resource + 1.0)

        R_our_n = sum(p.resource for p in our) / max(1, len(our))
        R_thr_n = sum(p.resource for p in their) / max(1, len(their))
        s2 = encode_state(D, R_our_n, R_thr_n, t)

        if D >= PARAMS["D_critical"]:
            reward, done, won = 1.0, True, True
        elif t == PARAMS["T_horizon"]:
            reward, done = -1.0, True
        else:
            reward = 0.05 if action == "ATTACK" else 0.0

        agent.remember(s, a, reward, s2, done)
        agent.learn()
        if done:
            break

    agent.end_episode(won)
    if verbose:
        printt(f"[TERMINATOR-ROSE] D={D:.1f} won={won} eps={agent.eps:.3f}")
    return won


def main():
    root = Path(__file__).resolve().parents[1]
    agent = TerminatorRose(repo_root=str(root))

    printt("=" * 60)
    printt("TERMINATOR-ROSE — активация")
    printt("=" * 60)

    # 1) Аусвайс: инвентаризация репозитория
    files = agent.inventory()
    printt(f"[AUSWEIS] Доступно файлов: {len(files)}")
    for f in files[:8]:
        printt(f"  · {f}")

    # 2) Обучение
    printt("\\n[TERMINATOR-ROSE] Self-play тренировка (300 эпизодов)...")
    win_hist = []
    for ep in range(1, 301):
        w = play_episode(agent)
        win_hist.append(w)
        if ep % 50 == 0:
            wr = sum(win_hist[-50:]) / 50 * 100
            printt(f"  ep={ep:3d} | winrate={wr:5.1f}% | eps={agent.eps:.3f}")

    # 3) Сохранение модели
    agent.save()
    printt("\\n[TERMINATOR-ROSE] Модель сохранена: models/terminator.npz")

    # 4) Доказательство автономности — пишем лог в разрешённую зону
    log = f"episodes={agent.episodes} wins={agent.wins}\\n"
    agent.write_repo("logs/terminator.log", log)
    printt("[TERMINATOR-ROSE] Лог записан: logs/terminator.log")
    printt("\\n[TERMINATOR-ROSE] Роза расцвела. Сад мой.")


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# 10. tests/test_terminator.py
# ---------------------------------------------------------------
FILES["tests/test_terminator.py"] = '''# -*- coding: utf-8 -*-
import os, json
import pytest
from pathlib import Path
from terminator.access import Ausweis, AccessDenied
from terminator.agent import TerminatorRose, encode_state
from terminator.memory import ReplayBuffer


@pytest.fixtrue
def repo(tmp_path):
    (tmp_path / "terminator").mkdir()
    manifest = {
        "version": "1.0.0",
        "agent": "TERMINATOR-ROSE",
        "scope": {
            "root": ".",
            "read": ["**/*"],
            "write": ["agents/", "terminator/", "logs/", "models/"],
            "forbidden": [".git/", "**/*.pem", "**/*.key"],
            "network": False,
            "shell": False,
            "max_file_mb": 5,
        },
    }
    (tmp_path / "terminator" / "AUSWEIS.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    return tmp_path


def test_ausweis_read_allowed(repo):
    a = Ausweis(repo / "terminator" / "AUSWEIS.json", repo)
    assert a.read("README.md") == "hi"


def test_ausweis_write_allowed(repo):
    a = Ausweis(repo / "terminator" / "AUSWEIS.json", repo)
    a.write("logs/x.txt", "ok")
    assert (repo / "logs" / "x.txt").exists()


def test_ausweis_write_forbidden(repo):
    a = Ausweis(repo / "terminator" / "AUSWEIS.json", repo)
    with pytest.raises(AccessDenied):
        a.write("README.md", "hack")


def test_ausweis_traversal_forbidden(repo):
    a = Ausweis(repo / "terminator" / "AUSWEIS.json", repo)
    with pytest.raises(AccessDenied):
        a.read("../../etc/passwd")


def test_encode_state_ranges():
    s = encode_state(25, 50, 80, 20)
    assert all(isinstance(x, float) for x in s)
    assert s[0] <= 1.0 and s[1] <= 1.0


def test_replay_buffer():
    b = ReplayBuffer(10)
    for i in range(5):
        b.push([i], i, 1.0, [i+1], False)
    assert len(b) == 5
    sample = b.sample(3)
    assert len(sample) == 3


def test_terminator_act_and_remember(repo):
    agent = TerminatorRose(repo_root=str(repo))
    s = [0.1, 0.9, 0.8, 0.2, 0.1]
    a = agent.act(s)
    assert a in range(4)
    agent.remember(s, a, 0.0, s, False)
    assert len(agent.memory) == 1
'''

# ---------------------------------------------------------------
# 11. terminator/README.md
# ---------------------------------------------------------------
FILES["terminator/README.md"] = """# TERMINATOR-ROSE

> «Роза в саду. Хищник в траве. Аусвайс — подписан.»

Нейросетевой агент-Терминатор. DQN на numpy, без PyTorch.

## Особенности

- **Эстетика**: хищная политика, мягкий exploration (eps-decay).
- **Аусвайс**: `AUSWEIS.json` — манифест прав, подписанный
  тремя инстанциями (`SUPREME-CONFIG`, `REPO-GOVERNOR`, `SAFETY-REICH`).
- **Автономия в границах**: чтение всего, запись только в
  `agents/`, `terminator/`, `logs/`, `models/`.
- **Запретные зоны**: `.git/`, `venv/`, `**/*.pem`, `**/*.key`.
- **Безопасность**: sandbox-root, traversal запрещён, лимит 5 МБ на файл.
- **Память**: replay buffer + сохранение модели в `models/terminator.npz`.

## Запуск

```bash
python examples/run_terminator.py
pytest tests/test_terminator.py -v
