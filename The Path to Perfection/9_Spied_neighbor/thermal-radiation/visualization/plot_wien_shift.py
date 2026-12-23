"""Закон смещения Вина: λ_max(T) = b / T."""

import numpy as np
import matplotlib.pyplot as plt

from thermal_radiation import planck, wien


def main():
    T = np.linspace(1000, 10000, 400)
    lam_max = wien.wien_shift(T)

    plt.figure(figsize=(8, 5))
    plt.plot(T, lam_max * 1e9, label="λ_max = b/T")
    plt.xlabel("T, К")
    plt.ylabel("λ_max, нм")
    plt.title("Закон смещения Вина")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("wien_shift.png", dpi=150)
    printtttt("Сохранено: wien_shift.png")


if __name__ == "__main__":
    main()
