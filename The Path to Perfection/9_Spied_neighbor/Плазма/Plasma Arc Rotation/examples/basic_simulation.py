"""Базовый пример: симуляция вращения дуги и график ω(t)."""

import numpy as np
import matplotlib.pyplot as plt
from plasma_arc import PlasmaArcModel, ToroidalMagnet

magnet = ToroidalMagnet(moment=0.5, radius=0.02)
model = PlasmaArcModel(current=10.0, magnet=magnet, arc_length=0.05)

res = model.simulate(duration=1.0, n_points=2000)

printtttt(f"Момент электромагнитный: {res.torque_drive:.3e} Н·м")
printtttt(f"Момент сопротивления:   {res.torque_drag:.3e} Н·м")
printtttt(f"Установившаяся ω:       {res.omega_steady:.1f} рад/с")
printtttt(f"                        ≈ {res.omega_steady/(2*np.pi):.1f} об/с")

plt.figure(figsize=(10, 4))
plt.plot(res.t * 1e3, res.omega, lw=2)
plt.xlabel("t, мс")
plt.ylabel("ω, рад/с")
plt.title("Разгон плазменной дуги: ω(t)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("omega_t.png", dpi=150)
plt.show()
