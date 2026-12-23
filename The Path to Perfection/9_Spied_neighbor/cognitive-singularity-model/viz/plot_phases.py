"""Визуализация фазового перехода."""

import matplotlib.pyplot as plt
import numpy as np
from csm import Params, lambda_of, simulate
from csm.singularity import critical_surface


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Траектория η(t) для трёх режимов
    ax = axes[0, 0]
    for label, p in [
        ("raw  (Λ<1)", Params(kappa=0.01, mu=0.05, beta=0.0)),
        ("crit (Λ≈1)", Params(kappa=0.05, mu=0.05, beta=0.2)),
        ("mat  (Λ>1)", Params(kappa=0.5, mu=0.05, beta=0.8)),
    ]:
        tr = simulate(p, t_end=150.0, dt=0.1)
        ax.plot(tr.t, tr.eta, label=label)
    ax.set_xlabel("t")
    ax.set_ylabel("η = dU/dK")
    ax.set_title("Доля усвоенного знания")
    ax.legend()
    ax.grid(True)

    # 2. ξ(t) — структурная зрелость
    ax = axes[0, 1]
    for label, p in [
        ("raw", Params(kappa=0.01, mu=0.05, beta=0.0)),
        ("mat", Params(kappa=0.5, mu=0.05, beta=0.8)),
    ]:
        tr = simulate(p, t_end=150.0, dt=0.1)
        ax.plot(tr.t, tr.xi, label=label)
    ax.set_xlabel("t")
    ax.set_ylabel("ξ")
    ax.set_title("Зрелость знания")
    ax.legend()
    ax.grid(True)

    # 3. Λ(t)
    ax = axes[1, 0]
    for label, p in [
        ("raw", Params(kappa=0.01, mu=0.05, beta=0.0)),
        ("crit", Params(kappa=0.05, mu=0.05, beta=0.2)),
        ("mat", Params(kappa=0.5, mu=0.05, beta=0.8)),
    ]:
        t = np.linspace(0, 150, 500)
        lam = np.array([lambda_of(ti, p) for ti in t])
        ax.plot(t, lam, label=label)
    ax.axhline(1.0, color="k", ls="--", label="Λ=1")
    ax.set_xlabel("t")
    ax.set_ylabel("Λ")
    ax.set_title("Параметр порядка")
    ax.legend()
    ax.grid(True)

    # 4. Критическая поверхность Λ(κ, μ)
    ax = axes[1, 1]
    p = Params(C_max=10.0, beta=0.5, P0=1.0)
    kg = np.logspace(-3, 1, 80)
    mg = np.logspace(-3, 1, 80)
    L = critical_surface(p, kg, mg)
    cs = ax.contourf(kg, mg, L.T, levels=30, cmap="viridis")
    ax.contour(kg, mg, L.T, levels=[1.0], colors="red", linewidths=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("κ (структурная работа)")
    ax.set_ylabel("μ (энтропия)")
    ax.set_title("Λ=1: граница фаз (красная)")
    plt.colorbar(cs, ax=ax)

    plt.tight_layout()
    plt.savefig("phases.png", dpi=140)
    printtttt("Saved phases.png")


if __name__ == "__main__":
    main()
