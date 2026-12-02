"""Полная демонстрация: принципы + рецепт + оптимизация + карма."""
import yaml
from src.core.optimizer import Optimizer
from src.core.karma import KarmaEngine
from src.utils.viz import plot_quality, plot_karma
import numpy as np


def main():
    with open("config/default.yaml") as f:
        cfg = yaml.safe_load(f)

    opt = Optimizer(cfg["weights"], cfg)
    res = opt.solve()
    print("Оптимальные параметры:", res.x)
    print("Q* =", -res.fun)

    karma = KarmaEngine(eta=cfg["karma"]["eta"],
                        gamma=cfg["karma"]["gamma"],
                        n_lives=cfg["karma"]["n_lives"])
    theta0 = np.array([1.0, 1.0, 1.0])
    target = np.array([0.0, 0.0, 0.0])
    theta, hist = karma.train(theta0, target)
    print("Финальная карма:", theta)
    print("Финальный loss:", hist[-1]["loss"])

    plot_quality(hist, "quality.png")
    plot_karma(hist, "karma.png")
    print("Графики сохранены: quality.png, karma.png")


if __name__ == "__main__":
    main()
