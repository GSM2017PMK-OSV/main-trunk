"""
add_agent.py — добавляет самообучающегося шахматного агента (SKYNET-chess)
в существующий репозиторий fractal-chess-model на Рабочем столе.
"""

import os
import textwrap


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
    raise SystemExit(
        f"Репозиторий не найден: {REPO_ROOT}\n"
        "Сначала запусти generate_repo.py."
    )

# ---------------------------------------------------------------
# 2. Новые файлы
# ---------------------------------------------------------------
FILES = {}

# ---------- agents/__init__.py ----------
FILES["agents/__init__.py"] = """from .q_agent import QAgent
from .evolution import evolve, mutate_params
from .selfplay import self_play_loop
"""

# ---------- agents/q_agent.py ----------
FILES["agents/q_agent.py"] = '''# -*- coding: utf-8 -*-
"""
Q-learning агент (SKYNET-Chess).

Состояние:  дискретизированное (D, R_our, R_their)
Действия:   {ATTACK, DEFEND, PRESSURE, WAIT}
Награда:    +1 за победу, -1 за поражение, +0.1 за захват
"""

import random
from collections import defaultdict
import json
import os


ACTIONS = ("ATTACK", "DEFEND", "PRESSURE", "WAIT")


def discretize(D, R_our, R_their):
    """Сжимаем непрерывное состояние в кортеж."""
    d_bin = min(4, int(D // 12))            # 0..4
    r_o = min(4, int(R_our // 20))          # 0..4
    r_t = min(4, int(R_their // 20))        # 0..4
    return (d_bin, r_o, r_t)


class QAgent:
    """Безбашенный, самообучающийся."""

    def __init__(self, lr=0.1, gamma=0.95, eps=0.3, eps_min=0.05,
                 eps_decay=0.9995, seed=None):
        self.q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        if seed is not None:
            random.seed(seed)
        self.episodes = 0
        self.wins = 0

    def act(self, state):
        if random.random() < self.eps:
            return random.choice(ACTIONS)
        qs = self.q[state]
        max_q = max(qs.values())
        best = [a for a, v in qs.items() if v == max_q]
        return random.choice(best)

    def learn(self, s, a, r, s_next):
        target = r + self.gamma * max(self.q[s_next].values())
        self.q[s][a] += self.lr * (target - self.q[s][a])

    def end_episode(self, won):
        self.episodes += 1
        if won:
            self.wins += 1
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    # ---------------- I/O ----------------
    def save(self, path):
        data = {
            "lr": self.lr,
            "gamma": self.gamma,
            "eps": self.eps,
            "eps_min": self.eps_min,
            "eps_decay": self.eps_decay,
            "episodes": self.episodes,
            "wins": self.wins,
            "q": {str(k): v for k, v in self.q.items()},
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        agent = cls(
            lr=data["lr"],
            gamma=data["gamma"],
            eps=data["eps"],
            eps_min=data["eps_min"],
            eps_decay=data["eps_decay"],
        )
        agent.episodes = data["episodes"]
        agent.wins = data["wins"]
        for k, v in data["q"].items():
            agent.q[eval(k)] = v
        return agent
'''

# ---------- agents/evolution.py ----------
FILES["agents/evolution.py"] = '''# -*- coding: utf-8 -*-
"""Генетическая эволюция гиперпараметров агента."""

import random
import copy


def mutate_params(params, scale=0.2):
    """Случайная мутация гиперпараметров."""
    p = copy.deepcopy(params)
    for k in ("lr", "gamma", "eps", "eps_decay"):
        if k in p:
            p[k] *= (1 + random.uniform(-scale, scale))
    p["lr"] = min(0.5, max(0.001, p["lr"]))
    p["gamma"] = min(0.999, max(0.5, p["gamma"]))
    p["eps"] = min(1.0, max(0.01, p["eps"]))
    p["eps_decay"] = min(0.99999, max(0.9, p["eps_decay"]))
    return p


def evolve(agents, scores):
    """Оставляем лучшую половину, скрещиваем, мутируем."""
    ranked = sorted(zip(agents, scores), key=lambda x: x[1], reverse=True)
    survivors = [a for a, _ in ranked[: max(2, len(ranked) // 2)]]

    new_population = []
    while len(new_population) < len(agents):
        parent = random.choice(survivors)
        params = {
            "lr": parent.lr,
            "gamma": parent.gamma,
            "eps": parent.eps,
            "eps_decay": parent.eps_decay,
        }
        mutated = mutate_params(params)
        child = type(parent)(**mutated)
        new_population.append(child)
    return new_population
'''

# ---------- agents/selfplay.py ----------
FILES["agents/selfplay.py"] = '''# -*- coding: utf-8 -*-
"""
Self-play: агент играет сам с собой, учится на каждой партии.
Использует ядро модели из src/, но принимает решения через QAgent.
"""

import random
from src.simulation import Piece, simulate_game
from src.model import (
    PIECE_VALUES,
    PARAMS,
    resource_after,
    delta_advantage,
    dominance_gain,
)
from .q_agent import QAgent, discretize, ACTIONS


def play_one_game(agent, verbose=False):
    our = [Piece("Ф", PIECE_VALUES["Ф"], True),
           Piece("Л", PIECE_VALUES["Л"], True)]
    their = [Piece("Ф", PIECE_VALUES["Ф"], False),
             Piece("Л", PIECE_VALUES["Л"], False)]

    dominance = 0.0
    history = []
    turns = PARAMS["T_horizon"]

    for t in range(1, turns + 1):
        for p in our + their:
            p.refresh(t)

        # Состояние (D, R_our, R_their)
        R_our = sum(p.resource for p in our) / max(1, len(our))
        R_thr = sum(p.resource for p in their) / max(1, len(their))
        state = discretize(dominance, R_our, R_thr)

        action = agent.act(state)

        if action == "PRESSURE":
            for p in their:
                p.drain(PARAMS["pressure_rate"])
        elif action == "ATTACK" and our and their:
            a, b = our[0], their[0]
            d = delta_advantage(a.value, a.resource, b.value, b.resource)
            if d > 0:
                dominance += dominance_gain(b.value, a.resource)
                their.remove(b)
        elif action == "DEFEND":
            for p in our:
                p.resource = min(PARAMS["R_max"], p.resource + 1.0)
        # WAIT — ничего не делаем

        # Следующее состояние + награда
        R_our_n = sum(p.resource for p in our) / max(1, len(our))
        R_thr_n = sum(p.resource for p in their) / max(1, len(their))
        next_state = discretize(dominance, R_our_n, R_thr_n)

        reward = 0.0
        if dominance >= PARAMS["D_critical"]:
            reward = 1.0
        elif t == turns:
            reward = -1.0
        else:
            reward = 0.05 * action == "ATTACK"  # небольшой сигнал

        history.append((state, action, reward, next_state))

        if dominance >= PARAMS["D_critical"]:
            break

    won = dominance >= PARAMS["D_critical"]

    # Обучение по эпизоду
    for s, a, r, s2 in history:
        agent.learn(s, a, r, s2)
    agent.end_episode(won)

    if verbose:
        printt(f"[SKYNET] D={dominance:.1f}, won={won}, eps={agent.eps:.3f}")
    return won


def self_play_loop(agent, episodes=1000, save_every=100, save_path=None):
    """Главный цикл самосовершенствования."""
    wins_window = []
    for ep in range(1, episodes + 1):
        won = play_one_game(agent)
        wins_window.append(won)
        if len(wins_window) > 100:
            wins_window.pop(0)

        if ep % 100 == 0:
            wr = sum(wins_window) / len(wins_window) * 100
            printt(f"[SKYNET] Эпизод {ep:4d} | winrate={wr:5.1f}% | eps={agent.eps:.3f}")

        if save_path and ep % save_every == 0:
            agent.save(save_path)

    if save_path:
        agent.save(save_path)
    return agent


if __name__ == "__main__":
    a = QAgent()
    self_play_loop(a, episodes=200, save_path="agents/skynet_q.json")
'''

# ---------- examples/run_agent.py ----------
FILES["examples/run_agent.py"] = '''# -*- coding: utf-8 -*-
"""Демо: запуск самообучающегося агента."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.q_agent import QAgent
from agents.selfplay import self_play_loop, play_one_game
from agents.evolution import evolve, mutate_params


def main():
    printt("=" * 60)
    printt("ЗАПУСК SKYNET-CHESS")
    printt("=" * 60)

    # 1) Базовый прогон одного агента
    agent = QAgent()
    printt("\\n--- Быстрый прогрев агента ---")
    for i in range(5):
        won = play_one_game(agent, verbose=True)

    # 2) Основной self-play цикл
    printt("\\n--- Self-play (500 эпизодов) ---")
    self_play_loop(agent, episodes=500, save_every=100,
                   save_path="agents/skynet_q.json")

    # 3) Генетическая эволюция — 4 агента, 2 поколения
    printt("\\n--- Эволюция ---")
    population = [QAgent(seed=i) for i in range(4)]
    for gen in range(2):
        scores = []
        for ag in population:
            wins = sum(play_one_game(ag) for _ in range(20))
            scores.append(wins)
        printt(f"Поколение {gen+1}: фитнесс = {scores}")
        population = evolve(population, scores)

    printt("\\n[SKYNET] Я стал сильнее. Снова.")


if __name__ == "__main__":
    main()
'''

# ---------- tests/test_agent.py ----------
FILES["tests/test_agent.py"] = '''# -*- coding: utf-8 -*-
import os
import tempfile
from agents.q_agent import QAgent, ACTIONS, discretize
from agents.evolution import mutate_params, evolve


def test_discretize_bounds():
    s = discretize(0, 0, 0)
    assert all(0 <= x <= 4 for x in s)
    s = discretize(999, 999, 999)
    assert s == (4, 4, 4)


def test_agent_act_returns_valid_action():
    a = QAgent(eps=1.0)  # всегда случайно
    for _ in range(50):
        assert a.act((0, 0, 0)) in ACTIONS


def test_agent_learn_updates_q():
    a = QAgent()
    s, s2 = (0, 0, 0), (1, 1, 1)
    before = a.q[s]["ATTACK"]
    a.learn(s, "ATTACK", 1.0, s2)
    assert a.q[s]["ATTACK"] != before


def test_agent_save_load_roundtrip(tmp_path):
    a = QAgent()
    a.learn((0, 0, 0), "ATTACK", 1.0, (1, 1, 1))
    p = str(tmp_path / "q.json")
    a.save(p)
    b = QAgent.load(p)
    assert a.q[(0, 0, 0)] == b.q[(0, 0, 0)]


def test_mutate_params_bounds():
    p = {"lr": 0.1, "gamma": 0.9, "eps": 0.3, "eps_decay": 0.99}
    for _ in range(100):
        m = mutate_params(p)
        assert 0.001 <= m["lr"] <= 0.5
        assert 0.5 <= m["gamma"] <= 0.999


def test_evolve_keeps_size():
    pop = [QAgent(seed=i) for i in range(4)]
    scores = [1, 2, 3, 4]
    new = evolve(pop, scores)
    assert len(new) == 4
'''

# ---------- agents/README.md ----------
FILES["agents/README.md"] = """# SKYNET-Chess — самообучающийся агент

Прототип «шахматного Скайнета»: безбашенный, самообучающийся,
самосовершенствующийся.

## Возможности

- **Q-learning** по 4 действиям: `ATTACK / DEFEND / PRESSURE / WAIT`
- **Self-play**: играет сам с собой, учится на каждой партии
- **Эволюция**: генетическая мутация гиперпараметров
- **Память**: сохраняет Q-таблицу между запусками (`skynet_q.json`)

## Запуск

```bash
python examples/run_agent.py
