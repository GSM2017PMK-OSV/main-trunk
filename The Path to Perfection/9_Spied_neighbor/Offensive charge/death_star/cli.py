"""CLI: demo, optimize, agents."""
import typer
from rich import print
from .config import ModelConfig
from .core.model import BlitzkriegModel
from .ml.recommender import Recommender
from .ml.agents import ScoutAgent, SniperAgent, CommanderAgent

app = typer.Typer(help="Death Star CLI")

@app.command()
def demo():
    """Демонстрация блицкрига (DJ)."""
    cfg = ModelConfig(n=4)
    m = BlitzkriegModel(cfg)
    f = lambda x: x & 1
    res = m.run(f, eps=0, shots=5, seed=42)
    print(f"[bold]DJ demo[/bold]: outcomes={res['outcomes']}")

@app.command()
def optimize(n: int = 8, q: float = 1e-3):
    """Рекомендация стратегии."""
    cfg = ModelConfig(n=n, q=q)
    rec = Recommender(cfg).recommend()
    print(rec)

@app.command()
def agents():
    """Запуск агентов."""
    ctx = {"n": 8, "q": 1e-3, "strong": True, "g": 10}
    for a in [ScoutAgent(), SniperAgent(), CommanderAgent()]:
        print(a.act(ctx))

if __name__ == "__main__":
    app()
