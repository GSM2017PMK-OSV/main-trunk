"""Визуализация роста эффективной энтропии."""

import random

import matplotlib.pyplot as plt
from ruliad import Observer, entropy_curve


def main():
    rng = random.Random(42)
    seq = [rng.randint(0, 10) for _ in range(500)]

    plt.figure(figsize=(10, 6))
    for budget in [100, 500, 2000, 10000]:
        o = Observer(budget=budget)
        curve = entropy_curve(seq, o, window=25)
        plt.plot(curve, label=f"budget={budget}")

    plt.xlabel("t")
    plt.ylabel("S_eff(t), бит")
    plt.title("Эффективная энтропия для наблюдателей с разным бюджетом")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("entropy.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
