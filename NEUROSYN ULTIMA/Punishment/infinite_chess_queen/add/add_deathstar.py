"""
add_deathstar.py — добавляет Рой агентов «Звезда Смерти»
(Swarm of Imperial Droids) в репозиторий fractal-chess-model.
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
# deathstar/__init__.py
# ---------------------------------------------------------------
FILES["deathstar/__init__.py"] = """from .droid import Droid, DroidType
from .swarm import Swarm
from .federation import Federation
from .deathstar import DeathStar
"""

# ---------------------------------------------------------------
# deathstar/droid.py
# ---------------------------------------------------------------
FILES["deathstar/droid.py"] = '''# -*- coding: utf-8 -*-
"""
Droid — базовая боевая единица роя.
Лёгкий multi-armed bandit с ε-greedy и типом (scout, gunner, shield).
"""

import random
import math


class DroidType:
    SCOUT = "scout"
    GUNNER = "gunner"
    SHIELD = "shield"
    ENGINEER = "engineer"


class Droid:
    def __init__(self, droid_id, dtype=DroidType.SCOUT, n_arms=4, seed=None):
        self.id = droid_id
        self.type = dtype
        self.n_arms = n_arms
        self.Q = [0.0] * n_arms
        self.N = [0] * n_arms
        self.eps = 0.2 if dtype == DroidType.SCOUT else 0.1
        self.rng = random.Random(seed if seed is not None else droid_id)
        self.alive = True

    def act(self):
        if not self.alive:
            return -1
        if self.rng.random() < self.eps:
            return self.rng.randrange(self.n_arms)
        mx = max(self.Q)
        best = [i for i, v in enumerate(self.Q) if v == mx]
        return self.rng.choice(best)

    def update(self, arm, reward):
        if arm < 0:
            return
        self.N[arm] += 1
        lr = 1.0 / (1 + self.N[arm])
        self.Q[arm] += lr * (reward - self.Q[arm])

    def best_arm(self):
        return max(range(self.n_arms), key=lambda i: self.Q[i])

    def status(self):
        return {
            "id": self.id,
            "type": self.type,
            "alive": self.alive,
            "best_arm": self.best_arm(),
            "best_q": max(self.Q) if self.Q else 0.0,
        }
'''

# ---------------------------------------------------------------
# deathstar/swarm.py
# ---------------------------------------------------------------
FILES["deathstar/swarm.py"] = '''# -*- coding: utf-8 -*-
"""
Swarm — эскадрилья дроидов.
Консенсус через голосование и агрегацию Q-значений.
"""

from collections import Counter
from .droid import Droid, DroidType


class Swarm:
    def __init__(self, size=9, n_arms=4, composition=None, seed=1):
        self.size = size
        self.n_arms = n_arms
        self.droids = []
        comp = composition or {
            DroidType.SCOUT: 0.4,
            DroidType.GUNNER: 0.3,
            DroidType.SHIELD: 0.2,
            DroidType.ENGINEER: 0.1,
        }
        idx = 0
        for dtype, frac in comp.items():
            n = max(1, int(round(size * frac)))
            for _ in range(n):
                if len(self.droids) >= size:
                    break
                self.droids.append(Droid(idx, dtype, n_arms, seed=seed + idx))
                idx += 1
        # добить до size
        while len(self.droids) < size:
            self.droids.append(Droid(idx, DroidType.SCOUT, n_arms, seed=seed + idx))
            idx += 1

    def vote(self):
        """Голосование: каждая рука — голос, с весом Q лучшего дроида."""
        counter = Counter()
        for d in self.droids:
            if not d.alive:
                continue
            a = d.best_arm()
            weight = max(0.1, d.Q[a])
            counter[a] += weight
        if not counter:
            return 0
        return counter.most_common(1)[0][0]

    def act_all(self):
        return [(d.id, d.act()) for d in self.droids if d.alive]

    def update_all(self, arm, reward):
        for d in self.droids:
            if d.alive:
                d.update(arm, reward)

    def casualties(self, fraction=0.1):
        """Часть дроидов выбывает (как в бою)."""
        alive = [d for d in self.droids if d.alive]
        n = max(1, int(len(alive) * fraction))
        for d in alive[-n:]:
            d.alive = False

    def reinforce(self):
        """Пополнение: новые дроиды вместо выбывших."""
        for d in self.droids:
            if not d.alive:
                d.alive = True
                d.Q = [0.0] * self.n_arms
                d.N = [0] * self.n_arms
                d.eps = 0.15

    def stats(self):
        alive = [d for d in self.droids if d.alive]
        return {
            "size": self.size,
            "alive": len(alive),
            "consensus_arm": self.vote(),
        }
'''

# ---------------------------------------------------------------
# deathstar/federation.py
# ---------------------------------------------------------------
FILES["deathstar/federation.py"] = '''# -*- coding: utf-8 -*-
"""
Federation — объединение эскадрилий.
Иерархия: Swarm → Federation → DeathStar.
"""

from .swarm import Swarm


class Federation:
    def __init__(self, n_swarms=3, swarm_size=9, n_arms=4, seed=10):
        self.swarms = [
            Swarm(size=swarm_size, n_arms=n_arms, seed=seed + 100 * i)
            for i in range(n_swarms)
        ]
        self.n_arms = n_arms

    def consensus(self):
        """Иерархический консенсус: голоса эскадрилий → общий курс."""
        votes = [s.vote() for s in self.swarms]
        return max(set(votes), key=votes.count)

    def act_all(self):
        return [s.act_all() for s in self.swarms]

    def update_all(self, arm, reward):
        for s in self.swarms:
            s.update_all(arm, reward)

    def apply_casualties(self, fraction=0.05):
        for s in self.swarms:
            s.casualties(fraction)

    def reinforce(self):
        for s in self.swarms:
            s.reinforce()

    def stats(self):
        return {
            "n_swarms": len(self.swarms),
            "total_droids": sum(len(s.droids) for s in self.swarms),
            "alive": sum(s.stats()["alive"] for s in self.swarms),
            "consensus": self.consensus(),
        }
'''

# ---------------------------------------------------------------
# deathstar/deathstar.py
# ---------------------------------------------------------------
FILES["deathstar/deathstar.py"] = '''# -*- coding: utf-8 -*-
"""
DeathStar — суперструктура.
Федерации → агрегированный сигнал → суперлазер.
"""

from pathlib import Path
from .federation import Federation


class DeathStar:
    def __init__(self, repo_root=".", n_federations=3, swarm_size=6,
                 n_arms=4, seed=13):
        self.root = Path(repo_root).resolve()
        self.n_arms = n_arms
        self.federations = [
            Federation(n_swarms=2, swarm_size=swarm_size,
                       n_arms=n_arms, seed=seed + 1000 * i)
            for i in range(n_federations)
        ]
        self.episodes = 0
        self.superlaser_charges = 0

    # ---------- бой ----------
    def engage(self, target_reward_fn=None):
        """Один такт боя: консенсус федераций → выстрел."""
        votes = [f.consensus() for f in self.federations]
        arm = max(set(votes), key=votes.count)

        reward = target_reward_fn(arm) if target_reward_fn else self._default_reward(arm)

        for f in self.federations:
            f.update_all(arm, reward)

        # износ и пополнение
        if self.episodes % 5 == 0:
            for f in self.federations:
                f.apply_casualties(0.05)
        if self.episodes % 7 == 0:
            for f in self.federations:
                f.reinforce()

        self.episodes += 1
        if reward > 0.7:
            self.superlaser_charges += 1
        return {"arm": arm, "reward": reward}

    def _default_reward(self, arm):
        """Имитация: рука 0 — лучшая, остальные шумят."""
        return 1.0 if arm == 0 else 0.2

    def superlaser(self):
        """Финальный выстрел: если зарядов достаточно — победа."""
        if self.superlaser_charges >= 3:
            return "FIRED"
        return "CHARGING"

    # ---------- состояние ----------
    def stats(self):
        return {
            "episodes": self.episodes,
            "superlaser_charges": self.superlaser_charges,
            "federations": [f.stats() for f in self.federations],
        }

    def describe(self):
        s = self.stats()
        alive = sum(f["alive"] for f in s["federations"])
        total = sum(f["total_droids"] for f in s["federations"])
        return (f"DEATH STAR активна. Федерации: {len(self.federations)}, "
                f"дроидов: {alive}/{total}, суперлазер: {self.superlaser()}.")
'''

# ---------------------------------------------------------------
# examples/run_deathstar.py
# ---------------------------------------------------------------
FILES["examples/run_deathstar.py"] = '''# -*- coding: utf-8 -*-
"""Звезда Смерти: запуск."""

import sys, os, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from deathstar.deathstar import DeathStar


def main():
    root = Path(__file__).resolve().parents[1]
    ds = DeathStar(repo_root=str(root), n_federations=3, swarm_size=6)
    printt("=" * 60)
    printt(ds.describe())
    printt("=" * 60)

    printt("\\n[IMPERIAL] Боевые эпизоды (500)...")
    for ep in range(1, 501):
        r = ds.engage()
        if ep % 100 == 0:
            printt(f"  ep={ep:3d} | arm={r['arm']} | reward={r['reward']:.2f} "
                  f"| charges={ds.superlaser_charges}")

    printt(f"\\n[IMPERIAL] {ds.describe()}")
    printt(f"[SUPERLASER] статус: {ds.superlaser()}")
    printt("\\n[VADER] I find your lack of faith disturbing.")


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_deathstar.py
# ---------------------------------------------------------------
FILES["tests/test_deathstar.py"] = '''# -*- coding: utf-8 -*-
import pytest
from deathstar.droid import Droid, DroidType
from deathstar.swarm import Swarm
from deathstar.federation import Federation
from deathstar.deathstar import DeathStar


def test_droid_act_valid():
    d = Droid(0, DroidType.GUNNER, n_arms=4)
    for _ in range(50):
        a = d.act()
        assert 0 <= a < 4


def test_droid_update_changes_q():
    d = Droid(0)
    before = d.Q[1]
    d.update(1, 1.0)
    assert d.Q[1] != before


def test_swarm_size_and_vote():
    s = Swarm(size=7, n_arms=4)
    assert len(s.droids) == 7
    v = s.vote()
    assert 0 <= v < 4


def test_swarm_casualties_and_reinforce():
    s = Swarm(size=10)
    s.casualties(0.5)
    alive1 = s.stats()["alive"]
    assert alive1 < 10
    s.reinforce()
    assert s.stats()["alive"] == 10


def test_federation_consensus():
    f = Federation(n_swarms=3, swarm_size=5)
    c = f.consensus()
    assert 0 <= c < 4


def test_deathstar_engage_and_charge():
    ds = DeathStar(n_federations=2, swarm_size=4)
    for _ in range(50):
        ds.engage()
    assert ds.episodes == 50
    assert ds.superlaser_charges >= 0
'''

# ---------------------------------------------------------------
# deathstar/README.md
# ---------------------------------------------------------------
FILES["deathstar/README.md"] = """# DEATH STAR — рой агентов Империи

> «I find your lack of faith disturbing.»

Коллективный разум: тысячи дроидов, объединённых в эскадрильи,
федерации и суперструктуру. Не одиночный хищник — **империя**.

## Иерархия
