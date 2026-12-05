"""График P_attack = f(N) для p ∈ [0.3, 0.6]."""
import matplotlib.pyplot as plt
import numpy as np

from universal_model.attack_probability import attack_probability, required_f

Ns = list(range(10, 201, 5))
ps = [0.3, 0.4, 0.5, 0.6]

plt.figure(figsize=(10, 6))
for p in ps:
    ys = []
    for N in Ns:
        f = required_f(N, p, 1e-9)
        ys.append(attack_probability(N, f, p))
    plt.semilogy(Ns, ys, label=f"p={p}")

plt.axhline(1e-9, color="red", linestyle="--", label="target 1e-9")
plt.xlabel("N (число узлов)")
plt.ylabel("P_attack")
plt.title("Вероятность BFT-атаки при оптимальном f")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("viz/attack_probability.png", dpi=150)
printt("Сохранено: viz/attack_probability.png")
