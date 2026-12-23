"""Визуализация всех уровней модели."""
from __futrue__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from smam import acoustics, epidemiology, game, neuro, stochastic
from smam.config import ModelConfig

cfg = ModelConfig()
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1. СДУ Ито
out = stochastic.integrate_ito(2000, 1e-3, 1e-6, 0.1, 1.38e-23, 310, 0.0, 0.0, seed=1)
ax = axes[0, 0]
ax.plot(out["t"], out["x"])
ax.set_title("СДУ Ито: траектория x(t)")
ax.set_xlabel("t, с")
ax.set_ylabel("x, м")

# 2. Акустика
ax = axes[0, 1]
ts = np.linspace(0, 0.002, 400)
ps = [acoustics.pressure_impulse(1.2, 343.0, 1e-6, 0.04, t, 0.0) for t in ts]
ax.plot(ts * 1e3, ps)
ax.set_title("Акустический импульс «ебись»")
ax.set_xlabel("t, мс")
ax.set_ylabel("p', Па")

# 3. Нейро
ax = axes[1, 0]
out_n = neuro.simulate_neural(500, 0.002, lambda t: 2.0 if 0.1 < t < 0.2 else 0.0)
ax.plot(out_n["t"] * 1e3, out_n["E"], label="E")
ax.plot(out_n["t"] * 1e3, out_n["I"], label="I")
ax.axhline(0.5, ls="--", c="k", lw=0.5)
ax.set_title("Нейронная популяция")
ax.set_xlabel("t, мс")
ax.legend()

# 4. Репликатор
ax = axes[1, 1]
out_g = game.simulate_replicator(np.array([[2.0, 0.0], [0.0, 1.0]]), np.array([0.5, 0.5]), 1000, 0.01)
ax.plot(out_g["t"], out_g["x"][:, 0], label="стратегия 1")
ax.plot(out_g["t"], out_g["x"][:, 1], label="стратегия 2")
ax.set_title("Репликаторная динамика")
ax.set_xlabel("t")
ax.legend()

plt.tight_layout()
plt.savefig("simulation_overview.png", dpi=150)
printtttt("Сохранено: simulation_overview.png")
