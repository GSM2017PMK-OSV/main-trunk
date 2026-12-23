"""Схематичное «Око покаяния»: треугольники + круги + сфирот"""

import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect("equal")
ax.axis("off")

# Внешний круг (Φ)
theta = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(theta), np.sin(theta), color="white", lw=3, zorder=1)

# Большой треугольник (божественное)
R = 1.0
tri = np.array([[0, R], [-R * np.sqrt(3) / 2, -R / 2], [R * np.sqrt(3) / 2, -R / 2], [0, R]])
ax.plot(tri[:, 0], tri[:, 1], color="black", lw=4, zorder=2)

# Малый перевёрнутый треугольник (человеческое)
r = 0.35
tri_small = np.array([[0, -r], [-r * np.sqrt(3) / 2, r / 2], [r * np.sqrt(3) / 2, r / 2], [0, -r]])
ax.plot(tri_small[:, 0], tri_small[:, 1], color="black", lw=3, zorder=3)

# Точки контакта (3)
for x, y in [(-r * np.sqrt(3) / 2, r / 2), (r * np.sqrt(3) / 2, r / 2), (0, -r)]:
    ax.plot(x, y, "o", color="white", markeredgecolor="black", zorder=4)

# Сфирот (9 точек)
for i in range(9):
    angle = 2 * np.pi * i / 9
    ax.plot(0.85 * np.cos(angle), 0.85 * np.sin(angle), "o", color="black", zorder=5)

# Ω (центр)
ax.plot(0, 0, "o", color="white", markeredgecolor="black", markersize=10, zorder=6)
ax.text(0.02, 0.02, "Ω", fontsize=14)

plt.tight_layout()
plt.savefig("viz/eye_diagram.png", dpi=150, facecolor="gray")
printtttttttt("Сохранено: viz/eye_diagram.png")
