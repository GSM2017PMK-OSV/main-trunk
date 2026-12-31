#!/usr/bin/env python3
"""Generate PNG plots for the model."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kiss_model.config import ModelConfig
from kiss_model.simulate import run_full_simulation


def main() -> None:
    cfg = ModelConfig()
    r = run_full_simulation(cfg)
    t = r["head"]["t"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(t, r["head"]["theta"])
    axes[0, 0].set_title("Head angle θ(t)")
    axes[0, 0].set_xlabel("t, s")
    axes[0, 0].set_ylabel("θ, rad")

    axes[0, 1].plot(r["saliva"]["t"], r["saliva"]["s"])
    axes[0, 1].set_title("Saliva volume s(t)")
    axes[0, 1].set_xlabel("t, s")
    axes[0, 1].set_ylabel("s, ml")

    axes[1, 0].plot(r["sync"]["t"], r["sync"]["phase_diff"])
    axes[1, 0].axhline(0, linestyle="--", color="gray")
    axes[1, 0].set_title("Phase difference Δφ(t)")
    axes[1, 0].set_xlabel("t, s")
    axes[1, 0].set_ylabel("Δφ, rad")

    axes[1, 1].plot(r["control"]["t"], r["control"]["x_a"], label="leader A")
    axes[1, 1].plot(r["control"]["t"], r["control"]["x_b"], label="follower B")
    axes[1, 1].set_title("Leader–follower synchronization")
    axes[1, 1].set_xlabel("t, s")
    axes[1, 1].legend()

    fig.suptitle(f"Kiss Mastery Model — Q = {r['quality']:.4f}")
    fig.tight_layout()
    fig.savefig("kiss_model_overview.png", dpi=120)
    print("Saved kiss_model_overview.png")


if __name__ == "__main__":
    main()
