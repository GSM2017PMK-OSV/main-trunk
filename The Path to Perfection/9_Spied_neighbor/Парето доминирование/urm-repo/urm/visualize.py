import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_beliefs(beliefs, states, path="visualizations/beliefs.png"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    beliefs = np.asarray(beliefs)
    plt.figure(figsize=(8, 4))
    for i, state in enumerate(states):
        plt.plot(beliefs[:, i], marker="o", label=state)
    plt.xlabel("Update step")
    plt.ylabel("Probability")
    plt.title("Belief evolution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_pareto(points, path="visualizations/pareto.png"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points)
    plt.figure(figsize=(7, 5))
    plt.scatter(pts[:, 0], pts[:, 1], c="tab:blue")
    plt.xlabel("Total cost")
    plt.ylabel("Expected loss")
    plt.title("Cost-loss tradeoff")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path
