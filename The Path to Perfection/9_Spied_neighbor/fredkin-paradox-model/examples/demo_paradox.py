"""Демонстрация парадокса Фредкина."""
import numpy as np

from fredkin.stopping import OptimalStopping
from fredkin.recursion import KleinRecursion
from fredkin import viz


def main():
    print("=== Similar alternatives (delta small) ===")
    res_similar = OptimalStopping(u1=10.0, u2=9.9, sigma=1.0, tau=0.05).solve()
    print(res_similar)

    print("\n=== Very different alternatives (delta large) ===")
    res_diff = OptimalStopping(u1=10.0, u2=100.0, sigma=1.0, tau=0.05).solve()
    print(res_diff)

    deltas = np.logspace(-2, 1, 50)
    fig1 = viz.plot_gain_cost_ratio(deltas, sigma=1.0, tau=0.05)
    fig1.savefig("demo_gain_cost.png", dpi=120, bbox_inches="tight")

    fig2 = viz.plot_thresholds(10.0, 9.9, 1.0, 0.05)
    fig2.savefig("demo_thresholds.png", dpi=120, bbox_inches="tight")

    rec = KleinRecursion(u1=10.0, u2=9.9, sigma=1.0, tau=0.05, budget=0.5)
    levels = rec.solve()
    print("\n=== Klein recursion levels ===")
    for l in levels:
        print(l)
    fig3 = viz.plot_klein_recursion(levels)
    fig3.savefig("demo_recursion.png", dpi=120, bbox_inches="tight")

    print("\nSaved: demo_gain_cost.png, demo_thresholds.png, demo_recursion.png")


if __name__ == "__main__":
    main()
