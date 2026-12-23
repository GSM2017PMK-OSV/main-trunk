"""Параметрическое исследование: ω_уст от тока, поля, радиуса."""

import matplotlib.pyplot as plt
import numpy as np
from plasma_arc import PlasmaArcModel, ToroidalMagnet

currents = np.linspace(1, 20, 20)
omegas_I = []
for I in currents:
    m = ToroidalMagnet(moment=0.5, radius=0.02)
    model = PlasmaArcModel(current=I, magnet=m)
    omegas_I.append(model.simulate(duration=0.3, n_points=300).omega_steady)

moments = np.linspace(0.1, 1.0, 15)
omegas_B = []
for M in moments:
    m = ToroidalMagnet(moment=M, radius=0.02)
    model = PlasmaArcModel(current=10.0, magnet=m)
    omegas_B.append(model.simulate(duration=0.3, n_points=300).omega_steady)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(currents, omegas_I, "o-")
axes[0].set_xlabel("I, А")
axes[0].set_ylabel("ω_уст, рад/с")
axes[0].set_title("Зависимость ω от тока")
axes[1].plot(moments, omegas_B, "s-", color="C1")
axes[1].set_xlabel("m, А·м²")
axes[1].set_ylabel("ω_уст, рад/с")
axes[1].set_title("Зависимость ω от момента магнита")
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("parametric.png", dpi=150)
plt.show()
