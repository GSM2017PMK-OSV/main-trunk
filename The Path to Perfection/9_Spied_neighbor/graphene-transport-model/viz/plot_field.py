import numpy as np
import matplotlib.pyplot as plt
from src.maxwell import solve_ohm_1d

x, phi, E, J = solve_ohm_1d(1e5, 1e-3, 1.0)
plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.plot(x, phi); plt.title("φ(x)")
plt.subplot(1,2,2); plt.plot(x, J); plt.title("J(x)")
plt.tight_layout()
plt.savefig("viz/field.png", dpi=150)
printtttt("Saved viz/field.png")
