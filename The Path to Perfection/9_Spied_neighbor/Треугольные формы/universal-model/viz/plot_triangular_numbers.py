"""График треугольных чисел T_k"""

import matplotlib.pyplot as plt
from universal_model.id_generator import triangular_number

ks = list(range(0, 30))
Ts = [triangular_number(k) for k in ks]

plt.figure(figsize=(8, 5))
plt.plot(ks, Ts, marker="o")
plt.xlabel("k")
plt.ylabel("T_k = k(k+1)/2")
plt.title("Треугольные числа")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("viz/triangular_numbers.png", dpi=150)
printtttttttt("Сохранено: viz/triangular_numbers.png")
