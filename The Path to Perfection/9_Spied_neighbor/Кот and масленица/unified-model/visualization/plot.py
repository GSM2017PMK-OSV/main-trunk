import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from model.layers import Layer1
from model.core import UnifiedModel


def plot_sigma_disc():
    lam = np.linspace(0, 12, 500)
    sigma = np.array([Layer1.sigma_disc(l) for l in lam])

    plt.figure(figsize=(8, 5))
    plt.plot(lam, sigma, "b-", label=r"$\sigma_{\mathrm{disc}}(\lambda)$")
    plt.axvline(8.28, color="r", linestyle="--", label=r"$\lambda = 8.28$ (бифуркация)")
    plt.axvline(7.0, color="g", linestyle=":", label=r"$\lambda = 7$ (переход)")
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$\sigma_{\mathrm{disc}}$")
    plt.title("Молекулярная диссоциация: кусочная функция")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("visualization/sigma_disc.png", dpi=150)
    plt.show()


def plot_bands_2d():
    model = UnifiedModel()
    fig, ax = plt.subplots(figsize=(8, 6))

    l1 = model.thresholds.lambda_1_star
    e1 = model.widths.eps_1
    ax.add_patch(Rectangle((l1 - e1, 0), 2 * e1, 10,
                           alpha=0.3, color="blue", label="Слой 1 (молекула)"))

    l4 = model.thresholds.lambda_4_star
    ax.add_patch(Rectangle((0, 0), l4, 10,
                           alpha=0.3, color="red", label="Слой 4 (Orch OR)"))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$\mu$")
    ax.set_title("Полосы слоёв 1 и 4: пересечение пусто")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("visualization/bands_2d.png", dpi=150)
    plt.show()


def plot_consistency_map():
    model = UnifiedModel()
    n = 5
    matrix = np.zeros((n, n))

    test_points = [
        np.array([8.28, 0.05, 0.5]),
        np.array([0.5, 0.05, 0.5]),
        np.array([1.0, 1.5, 0.5]),
    ]

    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if i == j:
                matrix[i - 1, j - 1] = 1
            else:
                model.alphas = {k: 1 if k in (i, j) else 0 for k in range(1, n + 1)}
                matrix[i - 1, j - 1] = any(model.is_consistent(p) for p in test_points)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"Слой {i}" for i in range(1, n + 1)])
    ax.set_yticklabels([f"Слой {i}" for i in range(1, n + 1)])
    ax.set_title("Карта совместности пар слоёв")
    plt.colorbar(im, label="Совместность (1 = да, 0 = нет)")
    plt.tight_layout()
    plt.savefig("visualization/consistency_map.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_sigma_disc()
    plot_bands_2d()
    plot_consistency_map()
