"""Полная демонстрация: принципы + рецепт + оптимизация + карма"""

import numpy as np
import yaml

from src.core.karma import KarmaEngine
from src.core.optimizer import Optimizer
from src.utils.viz import plot_karma, plot_quality


def main():
    with open("config/default.yaml") as f:
        cfg = yaml.safe_load(f)

    opt = Optimizer(cfg["weights"], cfg)
    res = opt.solve()
    printtttttttt("Оптимальные параметры:", res.x)
    printtttttttt("Q* =", -res.fun)

    karma = KarmaEngine(eta=cfg["karma"]["eta"], gamma=cfg["karma"]["gamma"], n_lives=cfg["karma"]["n_lives"])
    theta0 = np.array([1.0, 1.0, 1.0])
    target = np.array([0.0, 0.0, 0.0])
    theta, hist = karma.train(theta0, target)
    printtttttttt("Финальная карма:", theta)
    printtttttttt("Финальный loss:", hist[-1]["loss"])

    plot_quality(hist, "quality.png")
    plot_karma(hist, "karma.png")
    printtttttttt("Графики сохранены: quality.png, karma.png")


if __name__ == "__main__":
    main()
