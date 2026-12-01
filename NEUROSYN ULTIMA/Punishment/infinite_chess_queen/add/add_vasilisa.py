"""
add_vasilisa.py — добавляет Василису Прекрасную как верховного
координатора над всеми агентами репозитория.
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
# vasilisa/__init__.py
# ---------------------------------------------------------------
FILES["vasilisa/__init__.py"] = """from .terem import Terem
from .klubok import Klubok
from .zercaltse import Zercaltse
from .gusli import Gusli
from .vasilisa import Vasilisa
"""

# ---------------------------------------------------------------
# vasilisa/terem.py — совет агентов
# ---------------------------------------------------------------
FILES["vasilisa/terem.py"] = '''# -*- coding: utf-8 -*-
"""
Terem — терем, где собирается совет.
Регистрирует агентов, хранит их идентичность, управляет порядком.
"""


class Terem:
    def __init__(self):
        self.agents = {}          # name -> agent object
        self.order = []           # порядок регистрации
        self.roles = {}           # name -> роль в сказке

    def register(self, name, agent, role="слуга"):
        self.agents[name] = agent
        self.roles[name] = role
        self.order.append(name)
        return self

    def get(self, name):
        return self.agents.get(name)

    def members(self):
        return [{"name": n, "role": self.roles[n],
                 "type": type(self.agents[n]).__name__}
                for n in self.order]

    def council(self):
        return [n for n in self.order]
'''

# ---------------------------------------------------------------
# vasilisa/klubok.py — клубок-навигатор
# ---------------------------------------------------------------
FILES["vasilisa/klubok.py"] = '''# -*- coding: utf-8 -*-
"""
Klubok — волшебный клубок.
Решает, какому агенту отдать задачу (маршрутизация).
"""


class Klubok:
    def __init__(self, terem):
        self.terem = terem
        self.log = []

    def route(self, task, prefer=None):
        """
        Маршрутизация задачи: если указан prefer — идём к нему,
        иначе — циклический выбор по порядку регистрации.
        """
        if prefer and prefer in self.terem.agents:
            target = prefer
        else:
            if not self.terem.order:
                return None
            idx = len(self.log) % len(self.terem.order)
            target = self.terem.order[idx]
        self.log.append({"task": task, "to": target})
        return target

    def history(self):
        return list(self.log)
'''

# ---------------------------------------------------------------
# vasilisa/zercaltse.py — говорящее зеркальце (память/отчёт)
# ---------------------------------------------------------------
FILES["vasilisa/zercaltse.py"] = '''# -*- coding: utf-8 -*-
"""
Zercaltse — говорящее зеркальце.
Хранит историю решений и выдаёт отчёты.
"""

from datetime import datetime


class Zercaltse:
    def __init__(self):
        self.events = []

    def reflect(self, text, author="Василиса"):
        self.events.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "author": author,
            "text": text,
        })

    def ask(self, query=None):
        """На вопрос «свет мой, зеркальце, скажи» — вернуть последний отчёт."""
        if not self.events:
            return "Зеркальце молчит. Ничего не произошло."
        if query:
            relevant = [e for e in self.events if query.lower() in e["text"].lower()]
            if relevant:
                return relevant[-1]["text"]
        return self.events[-1]["text"]

    def chronicle(self, n=10):
        return self.events[-n:]
'''

# ---------------------------------------------------------------
# vasilisa/gusli.py — гусли-самогуды (логи)
# ---------------------------------------------------------------
FILES["vasilisa/gusli.py"] = '''# -*- coding: utf-8 -*-
"""
Gusli — гусли-самогуды.
Пишут логи в файл, чтобы потом можно было прочитать сказку.
"""

from pathlib import Path


class Gusli:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def play(self, line):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\\n")

    def read(self):
        if not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8")
'''

# ---------------------------------------------------------------
# vasilisa/vasilisa.py — сама Василиса
# ---------------------------------------------------------------
FILES["vasilisa/vasilisa.py"] = '''# -*- coding: utf-8 -*-
"""
Vasilisa — Василиса Прекрасная.
Верховный координатор. Мудрая, строгая, справедливая.
"""

from pathlib import Path
from .terem import Terem
from .klubok import Klubok
from .zercaltse import Zercaltse
from .gusli import Gusli


class Vasilisa:
    def __init__(self, repo_root=".", log_path="vasilisa/skazka.log"):
        self.root = Path(repo_root).resolve()
        self.terem = Terem()
        self.klubok = Klubok(self.terem)
        self.zercaltse = Zercaltse()
        self.gusli = Gusli(self.root / log_path)
        self.decrees = []       # указы

    # ---------- совет ----------
    def call_council(self, name, agent, role):
        self.terem.register(name, agent, role)
        self.zercaltse.reflect(f"В терем вошёл: {name} ({role}).")
        self.gusli.play(f"[СОВЕТ] {name} — {role}")
        return self

    def council_snapshot(self):
        return self.terem.members()

    # ---------- указы ----------
    def issue_decree(self, text, prefer=None):
        """Указ: кому и что делать."""
        target = self.klubok.route(task=text, prefer=prefer)
        decree = {"text": text, "target": target}
        self.decrees.append(decree)
        self.zercaltse.reflect(f"Указ: {text} → {target}", author="Василиса")
        self.gusli.play(f"[УКАЗ] {text} → {target}")
        return decree

    # ---------- исполнение ----------
    def execute(self, task, prefer=None, payload=None):
        """
        Василиса отдаёт задачу агенту.
        Агент должен иметь метод `handle(task, payload)`.
        """
        target = self.klubok.route(task, prefer)
        if target is None:
            return {"error": "Терем пуст — некого посылать."}
        agent = self.terem.get(target)
        if not hasattr(agent, "handle"):
            return {"error": f"Агент {target} не умеет handle()."}
        try:
            result = agent.handle(task, payload or {})
        except Exception as e:
            result = {"error": str(e)}
        self.zercaltse.reflect(f"Исполнено: {task} → {target} → {result}",
                               author="Василиса")
        self.gusli.play(f"[ДЕЛО] {task} → {target}: {result}")
        return {"target": target, "result": result}

    # ---------- зеркальце ----------
    def ask_mirror(self, query=None):
        return self.zercaltse.ask(query)

    def chronicle(self, n=10):
        return self.zercaltse.chronicle(n)

    # ---------- финал ----------
    def describe(self):
        n = len(self.terem.members())
        return (f"Василиса Прекрасная восседает в тереме. "
                f"На совете: {n} агентов. "
                f"Указов выдано: {len(self.decrees)}.")
'''

# ---------------------------------------------------------------
# vasilisa/adapters.py — адаптеры для существующих агентов
# ---------------------------------------------------------------
FILES["vasilisa/adapters.py"] = '''# -*- coding: utf-8 -*-
"""
Адаптеры: оборачиваем существующих агентов (TERMINATOR, KRAKEN, DEATH STAR)
в единый интерфейс `handle(task, payload)`.
"""


class TerminatorAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        if task == "train":
            episodes = payload.get("episodes", 10)
            for _ in range(episodes):
                s = [0.1, 0.9, 0.8, 0.2, 0.1]
                a = self.agent.act(s)
                self.agent.remember(s, a, 0.0, s, False)
                self.agent.learn()
                self.agent.end_episode(won=False)
            return {"trained": episodes}
        if task == "inventory":
            return {"files": len(self.agent.inventory())}
        return {"error": f"Terminator не знает задачу {task}"}


class KrakenAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        if task == "scan":
            return self.agent.abyss.stats()
        if task == "hunt":
            r = self.agent.hunt()
            return {"action": r["action"], "reward": r["reward"]}
        if task == "train":
            self.agent.train(episodes=payload.get("episodes", 10))
            return {"episodes": self.agent.episodes}
        if task == "glow":
            return {"top": self.agent.bioluminescence()}
        return {"error": f"Kraken не знает задачу {task}"}


class DeathStarAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        if task == "engage":
            n = payload.get("episodes", 10)
            last = None
            for _ in range(n):
                last = self.agent.engage()
            return {"last": last, "charges": self.agent.superlaser_charges}
        if task == "superlaser":
            return {"status": self.agent.superlaser()}
        if task == "stats":
            return self.agent.stats()
        return {"error": f"DeathStar не знает задачу {task}"}
'''

# ---------------------------------------------------------------
# examples/run_vasilisa.py
# ---------------------------------------------------------------
FILES["examples/run_vasilisa.py"] = '''# -*- coding: utf-8 -*-
"""Совет у Василисы Прекрасной."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from vasilisa.vasilisa import Vasilisa
from vasilisa.adapters import TerminatorAdapter, KrakenAdapter, DeathStarAdapter

# Импортируем уже созданных агентов
from terminator.agent import TerminatorRose
from kraken.kraken import Kraken
from deathstar.deathstar import DeathStar


def main():
    root = Path(__file__).resolve().parents[1]
    printt("=" * 64)
    printt("ТЕРЕМ ВАСИЛИСЫ ПРЕКРАСНОЙ")
    printt("=" * 64)

    # 1) Сажаем агентов в терем
    vas = Vasilisa(repo_root=str(root))
    t = TerminatorRose(repo_root=str(root))
    k = Kraken(repo_root=str(root), n_tentacles=3, length=4)
    d = DeathStar(repo_root=str(root), n_federations=2, swarm_size=4)

    vas.call_council("Терминатор-Роза", TerminatorAdapter(t), "хищник")
    vas.call_council("Кракен Наутилуса", KrakenAdapter(k), "бездна")
    vas.call_council("Звезда Смерти", DeathStarAdapter(d), "империя")

    printt("\\n[СОВЕТ]")
    for m in vas.council_snapshot():
        printt(f"  · {m['name']:20s} | {m['role']:10s} | {m['type']}")

    # 2) Указы Василисы — каждому своё дело
    printt("\\n[УКАЗЫ]")
    printt("  →", vas.issue_decree("Разведать репозиторий", prefer="Терминатор-Роза"))
    printt("  →", vas.issue_decree("Построить карту бездны", prefer="Кракен Наутилуса"))
    printt("  →", vas.issue_decree("Зарядить суперлазер", prefer="Звезда Смерти"))

    # 3) Исполнение
    printt("\\n[ДЕЛА]")
    r1 = vas.execute("inventory", prefer="Терминатор-Роза")
    printt("  Терминатор:", r1)
    r2 = vas.execute("scan", prefer="Кракен Наутилуса")
    printt("  Кракен:", r2)
    r3 = vas.execute("engage", prefer="Звезда Смерти", payload={"episodes": 5})
    printt("  Звезда Смерти:", r3)

    # 4) Зеркальце
    printt("\\n[ЗЕРКАЛЬЦЕ]")
    printt("  На вопрос 'бездны':", vas.ask_mirror("бездн"))
    printt("  Последнее:", vas.ask_mirror())

    # 5) Хроника
    printt("\\n[ХРОНИКА — последние 5 событий]")
    for e in vas.chronicle(5):
        printt(f"  {e['time']} | {e['author']}: {e['text']}")

    # 6) Финал
    printt("\\n" + "=" * 64)
    printt(vas.describe())
    printt("Сказка сказывается, дело делается.")
    printt("=" * 64)


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_vasilisa.py
# ---------------------------------------------------------------
FILES["tests/test_vasilisa.py"] = '''# -*- coding: utf-8 -*-
import pytest
from pathlib import Path
from vasilisa.vasilisa import Vasilisa
from vasilisa.terem import Terem
from vasilisa.klubok import Klubok
from vasilisa.zercaltse import Zercaltse
from vasilisa.adapters import TerminatorAdapter, KrakenAdapter, DeathStarAdapter


class Dummy:
    def handle(self, task, payload):
        return {"echo": task, "got": payload}


def test_terem_register_and_members():
    t = Terem()
    t.register("Иван", Dummy(), "царевич")
    t.register("Серый волк", Dummy(), "помощник")
    assert len(t.members()) == 2
    assert t.order == ["Иван", "Серый волк"]


def test_klubok_roundrobin():
    t = Terem()
    t.register("A", Dummy(), "a")
    t.register("B", Dummy(), "b")
    k = Klubok(t)
    assert k.route("задача1") == "A"
    assert k.route("задача2") == "B"
    assert k.route("задача3") == "A"


def test_klubok_prefer():
    t = Terem()
    t.register("A", Dummy(), "a")
    t.register("B", Dummy(), "b")
    k = Klubok(t)
    assert k.route("x", prefer="B") == "B"


def test_zercaltse_reflect_and_ask():
    z = Zercaltse()
    z.reflect("Василиса прекрасна")
    z.reflect("Сказке конец")
    assert "Василиса" in z.ask("прекрасна")
    assert z.ask() == "Сказке конец"


def test_vasilisa_execute(tmp_path):
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt")
    v.call_council("Иван", Dummy(), "царевич")
    r = v.execute("go", payload={"x": 1})
    assert r["target"] == "Иван"
    assert r["result"]["echo"] == "go"


def test_vasilisa_issue_decree(tmp_path):
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt")
    v.call_council("A", Dummy(), "a")
    d = v.issue_decree("сделай что-нибудь")
    assert d["target"] == "A"


def test_vasilisa_gusli_writes_log(tmp_path):
    v = Vasilisa(repo_root=str(tmp_path), log_path="gusli.log")
    v.call_council("A", Dummy(), "a")
    v.execute("test")
    content = (tmp_path / "gusli.log").read_text(encoding="utf-8")
    assert "СОВЕТ" in content
    assert "ДЕЛО" in content


def test_vasilisa_describe(tmp_path):
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt")
    v.call_council("A", Dummy(), "a")
    assert "Василиса" in v.describe()
'''

# ---------------------------------------------------------------
# vasilisa/README.md
# ---------------------------------------------------------------
FILES["vasilisa/README.md"] = """# ВАСИЛИСА ПРЕКРАСНАЯ — верховный координатор

> «Сказка сказывается, дело делается»

Объединяет всех агентов репозитория в единый совет.
Не командует — **правит**. Мудро, строго, по-сказочному.

## Иерархия
