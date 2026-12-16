import numpy as np
import matplotlib.pyplot as plt
from src.band_structure import dirac_dispersion, parabolic_dispersion

k = np.linspace(-2e9, 2e9, 400)
plt.figure(figsize=(8,5))
plt.plot(k, dirac_dispersion(k), label="Graphene |E|")
plt.plot(k, parabolic_dispersion(k), label="Graphite E(k)")
plt.xlabel("k [1/m]"); plt.ylabel("E [J]")
plt.legend(); plt.grid(True)
plt.title("Band structure")
plt.savefig("viz/dispersion.png", dpi=150)
print("Saved viz/dispersion.png")
