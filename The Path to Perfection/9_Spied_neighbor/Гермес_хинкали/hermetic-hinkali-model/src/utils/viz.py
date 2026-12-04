"""Визуализация модели."""

import matplotlib.pyplot as plt
import numpy as np


def plot_quality(history: list, path: str = "quality.png"):
    losses = [h["loss"] for h in history]
    plt.figure(figsize=(8, 4))
    plt.plot(losses, label="Loss (карма)")
    plt.xlabel("Жизнь / эпизод")
    plt.ylabel("L")
    plt.title("Обучение: снижение кармического долга")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_karma(theta_history: list, path: str = "karma.png"):
    arr = np.array([h["theta"] for h in theta_history])
    plt.figure(figsize=(8, 4))
    for i in range(arr.shape[1]):
        plt.plot(arr[:, i], label=f"theta_{i}")
    plt.xlabel("Жизнь")
    plt.ylabel("Параметр")
    plt.title("Эволюция души (theta)")
    plt.legend(fontsize=7)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
