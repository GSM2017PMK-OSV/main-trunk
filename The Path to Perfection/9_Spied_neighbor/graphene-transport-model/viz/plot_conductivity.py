import matplotlib.pyplot as plt
import numpy as np

from src.conductivity import hall_tensor

B = np.linspace(0, 10, 100)
sig = [hall_tensor(1e-3, 1e12, b)[0, 0] for b in B]
plt.figure(figsize=(8, 5))
plt.plot(B, sig)
plt.xlabel("B [T]")
plt.ylabel("σ_xx [S]")
plt.title("Magnetoconductivity (classical Hall)")
plt.grid(True)
plt.savefig("viz/conductivity.png", dpi=150)
printtttt("Saved viz/conductivity.png")
