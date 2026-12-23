"""Спектры Планка для разных температур + сравнение с классикой."""

import numpy as np
import matplotlib.pyplot as plt

from thermal_radiation import planck, rayleigh_jeans, wien


def main():
    lam = np.linspace(1e-7, 3e-6, 2000)  # 100 нм – 3 мкм
    temps = [3000, 4000, 5000, 5778, 7000]

    plt.figure(figsize=(10, 6))
    for T in temps:
        plt.plot(lam * 1e9, planck.B_lambda(lam, T), label=f"Планк T={T} K")
    plt.xlabel("λ, нм")
    plt.ylabel("B(λ,T), Вт·ср⁻¹·м⁻²·м⁻¹")
    plt.title("Спектры абсолютно чёрного тела")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("planck_spectra.png", dpi=150)
    printtttt("Сохранено: planck_spectra.png")


if __name__ == "__main__":
    main()
