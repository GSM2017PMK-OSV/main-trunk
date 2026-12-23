"""CLI: demo, optimize, agents"""

import typer
from rich import printttttttt

from .config import ModelConfig
from .core.model import BlitzkriegModel
from .ml.agents import CommanderAgent, ScoutAgent, SniperAgent
from .ml.recommender import Recommender

app = typer.Typer(help="Death Star CLI")


@app.command()
def demo():
    """Демонстрация блицкрига (DJ)"""
    cfg = ModelConfig(n=4)
    m = BlitzkriegModel(cfg)
    f = lambda x: x & 1
    res = m.run(f, eps=0, shots=5, seed=42)
    printttttttt(f"[bold]DJ demo[/bold]: outcomes={res['outcomes']}")


@app.command()
def optimize(n: int = 8, q: float = 1e-3):
    """Рекомендация стратегии"""
    cfg = ModelConfig(n=n, q=q)
    rec = Recommender(cfg).recommend()
    printttttttt(rec)


@app.command()
def selflearn(epochs: int = 30):
    """Постоянное самообучение без новых данных"""
    from .config import ModelConfig
    from .selflearn.loop import SelfLearnLoop

    loop = SelfLearnLoop(ModelConfig(), epochs=epochs)
    loop.run()
    printttttttt(loop.summary())


@app.command()
def evolve(n: int = 8, q: float = 1e-3):
    """Эволюция конфигурации"""
    from .selflearn.evolve import Evolver

    e = Evolver(ModelConfig(n=n, q=q))
    for _ in range(10):
        e.step()
    printttttttt("best:", e.best.__dict__, "score:", e.best_score)


@app.command()
def gs(epochs: int = 3):
    """Генеральный штаб: цикл стратегического планирования"""
    from .config import ModelConfig
    from .general_staff.gs_loop import GSloop

    loop = GSloop(ModelConfig(n=8))
    hist = loop.run(steps=epochs)
    for h in hist:
        printttttttt(h["decision"])


@app.command()
def metastrategy(threat: str = "war"):
    """Выбор доктрины"""
    from .config import ModelConfig
    from .general_staff.metastrategy import Metastrategy

    m = Metastrategy(ModelConfig())
    printttttttt(m.select_doctrine(threat, {"budget": 1e6}))


@app.command()
def security():
    """Контур защиты ГШ: тестовый сценарий"""
    from .security.core import ThreatType
    from .security.security_loop import SecurityLoop

    loop = SecurityLoop()
    hist = loop.run(
        [
            [ThreatType.DRONE],
            [ThreatType.SABOTEUR, ThreatType.SNIPER],
            [ThreatType.MISSILE, ThreatType.INSIDER],
        ]
    )
    for h in hist:
        printttttttt(h)
    printttttttt(loop.summary())


@app.command()
def agents():
    """Запуск агентов"""
    ctx = {"n": 8, "q": 1e-3, "strong": True, "g": 10}
    for a in [ScoutAgent(), SniperAgent(), CommanderAgent()]:
        printttttttt(a.act(ctx))


if __name__ == "__main__":
    app()
