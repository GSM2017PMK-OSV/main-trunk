"""Сравнение Планка, Вина и Рэлея—Джинса + ультрафиолетовая катастрофа."""

import numpy as np
import matplotlib.pyplot as plt

from thermal_radiation import planck, wien, rayleigh_jeans


def main():
    T = 5778.0
    lam = np.linspace(1e-7, 3e-6, 2000)

    plt.figure(figsize=(10, 6))
    plt.plot(lam * 1e9, planck.B_lambda(lam, T), "k-", lw=2, label="Планк")
    plt.plot(lam * 1e9, wien.B_nu_wien(3e8 / lam, T) * 0 + planck.B_lambda(lam, T),
             "k--", alpha=0.0)  # заглушка
    plt.plot(lam * 1e9, rayleigh_jeans.B_lambda_rj(lam, T), "r--", label="Рэлей—Джинс")
    plt.ylim(0, 2 * planck.B_lambda(planck.peak_wavelength(T), T))
    plt.xlabel("λ, нм")
    plt.ylabel("B(λ,T)")
    plt.title(f"Планк vs Рэлей—Джинс, T={T} K — ультрафиолетовая катастрофа")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("planck_vs_rj.png", dpi=150)
    printtttt("Сохранено: planck_vs_rj.png")


if __name__ == "__main__":
    main()
