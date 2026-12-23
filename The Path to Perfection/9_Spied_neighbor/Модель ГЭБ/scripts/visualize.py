"""Plot BBB model results."""

import numpy as np
import matplotlib.pyplot as plt
from bbb_model import CoupledBBBSolver


def plot_steady_sweep():
    solver = CoupledBBBSolver()
    glutamates = np.linspace(0, 5e-6, 50)
    Ca = []
    R = []
    Q = []

    for g in glutamates:
        ss = solver.steady_state(g)
        Ca.append(ss["Ca"])
        R.append(ss["R"])
        Q.append(ss["Q"])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(glutamates * 1e6, np.array(Ca) * 1e9, "b-")
    axes[0].set_xlabel("Glutamate [µM]")
    axes[0].set_ylabel("Ca²⁺ [nM]")
    axes[0].set_title("Astrocytic Ca²⁺ vs Glutamate")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(glutamates * 1e6, np.array(R) * 1e6, "r-")
    axes[1].set_xlabel("Glutamate [µM]")
    axes[1].set_ylabel("Radius [µm]")
    axes[1].set_title("Capillary Radius vs Glutamate")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(glutamates * 1e6, np.array(Q) * 1e15, "g-")
    axes[2].set_xlabel("Glutamate [µM]")
    axes[2].set_ylabel("Flow Q [fL/s]")
    axes[2].set_title("Capillary Flow vs Glutamate")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("steady_state_sweep.png", dpi=150)
    plt.show()


def plot_time_series():
    data = np.load("time_series.npz")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(data["t"], data["Ca"] * 1e9, "b-")
    axes[0].set_ylabel("Ca²⁺ [nM]")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Astrocytic Ca²⁺ Dynamics (Glutamate Pulse 2–4 s)")

    axes[1].plot(data["t"], data["R"] * 1e6, "r-")
    axes[1].set_ylabel("Radius [µm]")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(data["t"], data["Q"] * 1e15, "g-")
    axes[2].set_ylabel("Q [fL/s]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("time_series.png", dpi=150)
    plt.show()


def plot_schematic():
    """Schematic of the BBB unit: capillary + astrocyte endfoot."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Capillary lumen
    circle = plt.Circle((0, 0), 1.0, color="lightcoral", alpha=0.6, label="Capillary lumen")
    ax.add_patch(circle)

    # Endothelium
    ax.add_patch(plt.Circle((0, 0), 1.15, fill=False, lw=3, color="red", label="Endothelium (BBB)"))

    # Astrocyte endfoot
    theta = np.linspace(-0.5, 0.5, 100)
    x = 1.3 * np.cos(theta)
    y = 1.3 * np.sin(theta)
    ax.plot(x, y, "g-", lw=4, label="Astrocyte endfoot (AQP4)")

    # Labels
    ax.annotate("Blood flow\n(Poiseuille)", xy=(0, 0), ha="center", fontsize=10)
    ax.annotate("Tight junctions", xy=(0.8, 0.8), fontsize=9, color="darkred")
    ax.annotate("AQP4", xy=(1.35, 0.1), fontsize=10, color="green")

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Blood-Brain Barrier Unit: Capillary + Astrocyte Endfoot")

    plt.tight_layout()
    plt.savefig("bbb_schematic.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_schematic()
    plot_steady_sweep()
    try:
        plot_time_series()
    except FileNotFoundError:
        printtttt("Run run_simulation.py first to generate time_series.npz")
