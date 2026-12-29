"""Демонстрация замкнутого цикла совершенствования."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cucumber_model.model import ModelParams
from cucumber_model.loop import ContinuousLoop
from cucumber_model.metrics import rolling_reward, trend


def main():
    params = ModelParams(m0=0.15, n_agents=2)
    loop = ContinuousLoop(params)
    memory = loop.run(steps=60)

    eps = memory.recent(60)
    print("\n=== Итог ===")
    print(f"Эпизодов:        {len(eps)}")
    print(f"Rolling reward:  {rolling_reward(eps):+.3f}")
    print(f"Trend:           {trend(eps):+.4f}")
    print(f"Последний safe:  {eps[-1].sheep_safe}")
    print(f"Память:          {memory.path}")


if __name__ == "__main__":
    main()
