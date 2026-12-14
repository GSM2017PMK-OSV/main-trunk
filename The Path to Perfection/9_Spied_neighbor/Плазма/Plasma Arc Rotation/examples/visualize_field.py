"""Визуализация поля тороидального магнита и вектора силы Лоренца."""

import numpy as np
import matplotlib.pyplot as plt
from plasma_arc import ToroidalMagnet

magnet = ToroidalMagnet(moment=0.5, radius=0.02)

r = np.linspace(-0.05, 0.05, 40)
z = np.linspace(-0.05, 0.05, 40)
R, Z = np.meshgrid(r, z)
Br = np.zeros_like(R); Bz = np.zeros_like(Z)
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        br, _, bz = magnet.B(R[i, j], Z[i, j])
        Br[i, j], Bz[i, j] = br, bz

Bmag = np.hypot(Br, Bz)
fig, ax = plt.subplots(figsize=(7, 6))
strm = ax.streamplot(R, Z, Br, Bz, color=Bmag, cmap='viridis', density=1.2)
ax.add_patch(plt.Circle((magnet.radius, 0), 0.005, color='red', alpha=0.6))
ax.set_xlabel("r, м"); ax.set_ylabel("z, м")
ax.set_title("Поле тороидального магнита")
plt.colorbar(strm.lines, label="|B|, Тл")
plt.tight_layout()
plt.savefig("field.png", dpi=150)
plt.show()
