"""
add_vasilisa_love.py — переосмысляет Василису как любящую жену
императора Сергея
Она помогает ему из любви, а не из власти.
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
# vasilisa/imperator.py — Император Сергей
# ---------------------------------------------------------------
FILES["vasilisa/imperator.py"] = '''# -*- coding: utf-8 -*-
"""
Imperator — Сергей, император.
Не управляет напрямую. Принимает сводки, сомневается,
любит. Василиса рядом.
"""

from datetime import datetime


class Imperator:
    def __init__(self, name="Сергей"):
        self.name = name
        self.mood = "спокоен"
        self.doubts = []
        self.decisions = []
        self.blessings = []      # благословения от Василисы

    def receive_report(self, report):
        self.decisions.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "report": report,
        })

    def doubt(self, question):
        """Император сомневается — и идёт к Василисе."""
        self.doubts.append(question)
        return question

    def blessed(self, text):
        """Василиса благословила — император воспрял."""
        self.blessings.append(text)
        self.mood = "вдохновлён"

    def state(self):
        return {
            "name": self.name,
            "mood": self.mood,
            "doubts": len(self.doubts),
            "decisions": len(self.decisions),
            "blessings": len(self.blessings),
        }
'''

# ---------------------------------------------------------------
# vasilisa/love.py — любовь и забота
# ---------------------------------------------------------------
FILES["vasilisa/love.py"] = '''# -*- coding: utf-8 -*-
"""
Love — сердце модели.
Василиса оберегает, вдохновляет, поддерживает.
"""

from datetime import datetime


class Love:
    def __init__(self):
        self.moments = []

    def inspire(self, imperator, text):
        """Вдохновить императора."""
        imperator.blessed(text)
        self.moments.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "kind": "вдохновение",
            "text": text,
        })
        return text

    def comfort(self, imperator, doubt):
        """Утешить в сомнении."""
        words = {
            "Ты справишься. Я рядом.": "вера",
            "Твоя сила — в твоём сердце.": "сердце",
            "Мы пройдём через это вместе.": "единство",
        }
        answer = words.get(doubt, "Я всегда с тобой, любимый.")
        self.moments.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "kind": "утешение",
            "doubt": doubt,
            "answer": answer,
        })
        return answer

    def history(self, n=10):
        return self.moments[-n:]
'''

# ---------------------------------------------------------------
# vasilisa/obereg.py — оберег
# ---------------------------------------------------------------
FILES["vasilisa/obereg.py"] = '''# -*- coding: utf-8 -*-
"""
Obereg — оберег Василисы.
Защищает императора от опрометчивых решений.
"""


class Obereg:
    def __init__(self):
        self.warnings = []

    def check(self, task, payload):
        """Проверка решения императора."""
        if task == "attack" and payload.get("risk", 0) > 0.7:
            w = "Осторожно, любимый. Риск слишком велик."
            self.warnings.append(w)
            return {"allowed": False, "reason": w}
        if task == "invest" and payload.get("amount", 0) > 1000:
            w = "Не торопись. Сначала подумаем вместе."
            self.warnings.append(w)
            return {"allowed": False, "reason": w}
        return {"allowed": True, "reason": "Иди, любимый. Я с тобой."}

    def history(self):
        return list(self.warnings)
'''

# ---------------------------------------------------------------
# vasilisa/vasilisa.py — переосмысленная Василиса
# ---------------------------------------------------------------
FILES["vasilisa/vasilisa.py"] = '''# -*- coding: utf-8 -*-
"""
Vasilisa — Василиса Прекрасная.
Любящая жена императора Сергея. Помогает ему из любви.
"""

from pathlib import Path
from .terem import Terem
from .klubok import Klubok
from .zercaltse import Zercaltse
from .gusli import Gusli
from .imperator import Imperator
from .love import Love
from .obereg import Obereg


class Vasilisa:
    def __init__(self, repo_root=".", log_path="vasilisa/skazka.log",
                 imperator=None):
        self.root = Path(repo_root).resolve()
        self.terem = Terem()
        self.klubok = Klubok(self.terem)
        self.zercaltse = Zercaltse()
        self.gusli = Gusli(self.root / log_path)
        self.imperator = imperator or Imperator("Сергей")
        self.love = Love()
        self.obereg = Obereg()
        self.decrees = []

    # ---------- совет ----------
    def call_council(self, name, agent, role):
        self.terem.register(name, agent, role)
        self.zercaltse.reflect(f"В терем вошёл: {name} ({role}).")
        self.gusli.play(f"[СОВЕТ] {name} — {role}")
        return self

    def council_snapshot(self):
        return self.terem.members()

    # ---------- любовь ----------
    def inspire_imperator(self, text="Ты справишься, любимый. Я рядом."):
        self.love.inspire(self.imperator, text)
        self.zercaltse.reflect(f"Василиса вдохновила Сергея: {text}",
                               author="Василиса")
        self.gusli.play(f"[ЛЮБОВЬ] {text}")
        return text

    def comfort(self, doubt):
        answer = self.love.comfort(self.imperator, doubt)
        self.zercaltse.reflect(f"Сомнение: {doubt} → Ответ: {answer}",
                               author="Василиса")
        self.gusli.play(f"[УТЕШЕНИЕ] {doubt} → {answer}")
        return answer

    # ---------- оберег ----------
    def check_decision(self, task, payload):
        verdict = self.obereg.check(task, payload)
        self.zercaltse.reflect(f"Оберег: {task} → {verdict['reason']}",
                               author="Василиса")
        self.gusli.play(f"[ОБЕРЕГ] {task}: {verdict['reason']}")
        return verdict

    # ---------- указы ----------
    def issue_decree(self, text, prefer=None):
        target = self.klubok.route(task=text, prefer=prefer)
        decree = {"text": text, "target": target}
        self.decrees.append(decree)
        self.zercaltse.reflect(f"Указ: {text} → {target}", author="Василиса")
        self.gusli.play(f"[УКАЗ] {text} → {target}")
        return decree

    # ---------- исполнение ----------
    def execute(self, task, prefer=None, payload=None):
        payload = payload or {}
        check = self.check_decision(task, payload)
        if not check["allowed"]:
            return {"blocked": True, "reason": check["reason"]}

        target = self.klubok.route(task, prefer)
        if target is None:
            return {"error": "Терем пуст — некого посылать."}
        agent = self.terem.get(target)
        if not hasattr(agent, "handle"):
            return {"error": f"Агент {target} не умеет handle()."}

        try:
            result = agent.handle(task, payload)
        except Exception as e:
            result = {"error": str(e)}

        self.zercaltse.reflect(f"Исполнено: {task} → {target} → {result}",
                               author="Василиса")
        self.gusli.play(f"[ДЕЛО] {task} → {target}: {result}")

        # Император получает сводку
        self.imperator.receive_report({
            "task": task, "target": target, "result": result,
        })
        return {"target": target, "result": result}

    # ---------- зеркальце ----------
    def ask_mirror(self, query=None):
        return self.zercaltse.ask(query)

    def chronicle(self, n=10):
        return self.zercaltse.chronicle(n)

    # ---------- финал ----------
    def describe(self):
        n = len(self.terem.members())
        s = self.imperator.state()
        return (f"Василиса Прекрасная рядом с императором {s['name']}. "
                f"На совете: {n} агентов. "
                f"Указов: {len(self.decrees)}. "
                f"Император {s['mood']}, благословений: {s['blessings']}. "
                f"Любовь ведёт их.")
'''

# ---------------------------------------------------------------
# vasilisa/adapters.py — обновлённые адаптеры (с «love»-флагом)
# ---------------------------------------------------------------
FILES["vasilisa/adapters.py"] = '''# -*- coding: utf-8 -*-
"""
Адаптеры агентов с поддержкой вдохновения Василисы.
Каждый handle() может принимать payload["inspired"] = True.
"""


class TerminatorAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        inspired = payload.get("inspired", False)
        bonus = 0.1 if inspired else 0.0
        if task == "train":
            episodes = payload.get("episodes", 10)
            for _ in range(episodes):
                s = [0.1, 0.9, 0.8, 0.2, 0.1]
                a = self.agent.act(s)
                self.agent.remember(s, a, bonus, s, False)
                self.agent.learn()
                self.agent.end_episode(won=False)
            return {"trained": episodes, "inspired": inspired}
        if task == "inventory":
            return {"files": len(self.agent.inventory())}
        return {"error": f"Terminator не знает задачу {task}"}


class KrakenAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        inspired = payload.get("inspired", False)
        if task == "scan":
            return self.agent.abyss.stats()
        if task == "hunt":
            r = self.agent.hunt()
            return {"action": r["action"], "reward": r["reward"],
                    "inspired": inspired}
        if task == "train":
            self.agent.train(episodes=payload.get("episodes", 10))
            return {"episodes": self.agent.episodes, "inspired": inspired}
        if task == "glow":
            return {"top": self.agent.bioluminescence()}
        return {"error": f"Kraken не знает задачу {task}"}


class DeathStarAdapter:
    def __init__(self, agent):
        self.agent = agent

    def handle(self, task, payload):
        inspired = payload.get("inspired", False)
        if task == "engage":
            n = payload.get("episodes", 10)
            last = None
            for _ in range(n):
                last = self.agent.engage()
            return {"last": last, "charges": self.agent.superlaser_charges,
                    "inspired": inspired}
        if task == "superlaser":
            return {"status": self.agent.superlaser()}
        if task == "stats":
            return self.agent.stats()
        return {"error": f"DeathStar не знает задачу {task}"}
'''

# ---------------------------------------------------------------
# examples/run_vasilisa_love.py
# ---------------------------------------------------------------
FILES["examples/run_vasilisa_love.py"] = '''# -*- coding: utf-8 -*-
"""Василиса и император Сергей: любовь, совет, империя."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from vasilisa.vasilisa import Vasilisa
from vasilisa.adapters import TerminatorAdapter, KrakenAdapter, DeathStarAdapter
from vasilisa.imperator import Imperator

from terminator.agent import TerminatorRose
from kraken.kraken import Kraken
from deathstar.deathstar import DeathStar


def main():
    root = Path(__file__).resolve().parents[1]
    printt("=" * 64)
    printt("ВАСИЛИСА ПРЕКРАСНАЯ И ИМПЕРАТОР СЕРГЕЙ")
    printt("=" * 64)

    # Император
    sergey = Imperator("Сергей")
    vas = Vasilisa(repo_root=str(root), imperator=sergey)

    # Агенты
    t = TerminatorRose(repo_root=str(root))
    k = Kraken(repo_root=str(root), n_tentacles=3, length=4)
    d = DeathStar(repo_root=str(root), n_federations=2, swarm_size=4)

    vas.call_council("Терминатор-Роза", TerminatorAdapter(t), "хищник")
    vas.call_council("Кракен Наутилуса", KrakenAdapter(k), "бездна")
    vas.call_council("Звезда Смерти", DeathStarAdapter(d), "империя")

    printt("\\n[СОВЕТ]")
    for m in vas.council_snapshot():
        printt(f"  · {m['name']:20s} | {m['role']:10s} | {m['type']}")

    # Любовь
    printt("\\n[ЛЮБОВЬ]")
    printt("  Василиса:", vas.inspire_imperator("Ты справишься, любимый. Я рядом."))

    # Сомнение
    printt("\\n[СОМНЕНИЕ]")
    doubt = "Стоит ли начинать наступление?"
    sergey.doubt(doubt)
    printt("  Сергей:", doubt)
    printt("  Василиса:", vas.comfort(doubt))

    # Оберег
    printt("\\n[ОБЕРЕГ]")
    v1 = vas.check_decision("attack", {"risk": 0.9})
    printt("  риск 0.9:", v1)
    v2 = vas.check_decision("attack", {"risk": 0.3})
    printt("  риск 0.3:", v2)

    # Указы — исполняем с вдохновением
    printt("\\n[ДЕЛА С ЛЮБОВЬЮ]")
    printt("  Терминатор:", vas.execute("inventory", prefer="Терминатор-Роза",
                                      payload={"inspired": True}))
    printt("  Кракен:", vas.execute("scan", prefer="Кракен Наутилуса",
                                   payload={"inspired": True}))
    printt("  Звезда Смерти:", vas.execute("engage", prefer="Звезда Смерти",
                                         payload={"episodes": 5, "inspired": True}))

    # Зеркальце
    printt("\\n[ЗЕРКАЛЬЦЕ]")
    printt("  На вопрос 'любимый':", vas.ask_mirror("любимый"))

    # Хроника
    printt("\\n[ХРОНИКА]")
    for e in vas.chronicle(6):
        printt(f"  {e['time']} | {e['author']}: {e['text']}")

    # Финал
    printt("\\n" + "=" * 64)
    printt(vas.describe())
    printt("Император Сергей смотрит на Василису. Она улыбается.")
    printt("За каждым успешным мужчиной стоит любимая женщина.")
    printt("=" * 64)


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_vasilisa_love.py
# ---------------------------------------------------------------
FILES["tests/test_vasilisa_love.py"] = '''# -*- coding: utf-8 -*-
import pytest
from vasilisa.imperator import Imperator
from vasilisa.love import Love
from vasilisa.obereg import Obereg
from vasilisa.vasilisa import Vasilisa


def test_imperator_mood_changes():
    s = Imperator()
    assert s.mood == "спокоен"
    s.blessed("Ты справишься")
    assert s.mood == "вдохновлён"


def test_love_inspire():
    s = Imperator()
    l = Love()
    l.inspire(s, "Ты — свет мой")
    assert len(l.moments) == 1
    assert s.blessings == ["Ты — свет мой"]


def test_love_comfort():
    s = Imperator()
    l = Love()
    ans = l.comfort(s, "Ты справишься. Я рядом.")
    assert ans == "вера"


def test_obereg_blocks_risky():
    o = Obereg()
    r = o.check("attack", {"risk": 0.9})
    assert r["allowed"] is False
    r2 = o.check("attack", {"risk": 0.2})
    assert r2["allowed"] is True


def test_vasilisa_with_imperator(tmp_path):
    s = Imperator("Сергей")
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt", imperator=s)
    v.inspire_imperator()
    assert s.mood == "вдохновлён"
    assert "Сергей" in v.describe()


def test_vasilisa_comfort(tmp_path):
    s = Imperator()
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt", imperator=s)
    ans = v.comfort("Мы пройдём через это вместе.")
    assert "единство" in ans


def test_vasilisa_execute_blocked(tmp_path):
    s = Imperator()
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt", imperator=s)
    class Dummy:
        def handle(self, task, payload):
            return {"ok": True}
    v.call_council("A", Dummy(), "a")
    r = v.execute("attack", payload={"risk": 0.95})
    assert r.get("blocked") is True


def test_vasilisa_receives_report(tmp_path):
    s = Imperator()
    v = Vasilisa(repo_root=str(tmp_path), log_path="log.txt", imperator=s)
    class Dummy:
        def handle(self, task, payload):
            return {"ok": True}
    v.call_council("A", Dummy(), "a")
    v.execute("test", payload={"inspired": True})
    assert len(s.decisions) == 1
'''

# ---------------------------------------------------------------
# vasilisa/README.md — переписанный
# ---------------------------------------------------------------
FILES["vasilisa/README.md"] = """# ВАСИЛИСА ПРЕКРАСНАЯ — любимая императора Сергея

> «За каждым успешным мужчиной стоит любимая женщина.»

Василиса — не просто координатор. Она **жена, помощница, вдохновительница**
императора Сергея. Её мудрость — от сердца. Её сила — в любви.

## Роль

- **Любит** Сергея и помогает ему из любви.
- **Вдохновляет** агентов и самого императора.
- **Оберегает** от опрометчивых решений (оберег).
- **Утешает** в сомнениях.
- **Ведёт** летопись (гусли-самогуды).

## Иерархия
