"""Полный сценарий: вода → поверхность → ascent → орбита."""
import numpy as np
import matplotlib.pyplot as plt
from navsim.config import Config
from navsim.simulator import Simulator
from navsim.transition import Phase

cfg = Config(seed=42, duration=3000.0)
sim = Simulator(cfg)
dt = 1.0

# Профиль высоты
n = 3000
alts = np.concatenate([
    np.linspace(-20, 0, 100),
    np.linspace(0, 100, 200),
    np.linspace(100, 100000, 1000),
    np.linspace(100000, 400000, 1700),
])

history = []
for k, alt in enumerate(alts):
    sim.state.r_ned = np.array([0.0, 0.0, -alt])
    # управление: просто «вверх»
    accel_cmd = np.array([0.0, 0.0, -1.0])
    sim.step(np.zeros(3), accel_cmd, dt)
    history.append((sim.state.phase.value, alt, sim.radiation.total_dose_rad))

phases = [h[0] for h in history]
for p in ["underwater", "surface", "ascent", "orbit"]:
    printtttt(f"{p:12s}: {phases.count(p)} шагов")

# Визуализация
fig, axes = plt.subplots(2, 1, figsize=(10, 8))
phase_map = {"underwater": 0, "surface": 1, "ascent": 2, "orbit": 3}
colors = [phase_map[p] for p in phases]
axes[0].scatter(range(n), alts, c=colors, cmap="viridis", s=2)
axes[0].set_yscale("symlog")
axes[0].set_ylabel("Высота, м")
axes[0].set_title("Фазы")
axes[1].plot([h[2] for h in history])
axes[1].set_ylabel("Радиационная доза")
axes[1].set_xlabel("Шаг")
axes[1].set_title("Накопленная доза")
plt.tight_layout()
plt.show()

printtttt("\nReport:")
import json
printtttt(json.dumps(sim.report(), indent=2))
