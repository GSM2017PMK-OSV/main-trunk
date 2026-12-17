"""Визуализация."""
import numpy as np
import matplotlib.pyplot as plt

def plot_trajectory(r_true: np.ndarray, r_est: np.ndarray,
                    title: str = "Trajectory"):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(r_true[:, 1], r_true[:, 0], 'k-', label='true')
    ax.plot(r_est[:, 1], r_est[:, 0], 'r--', label='estimate')
    ax.set_xlabel('East, m')
    ax.set_ylabel('North, m')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    return fig

def plot_swarm(histories: list[np.ndarray], title: str = "Swarm"):
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, h in enumerate(histories):
        ax.plot(h[:, 1], h[:, 0], '-', label=f'agent {i}')
        ax.plot(h[-1, 1], h[-1, 0], 'o')
    ax.set_xlabel('East, m')
    ax.set_ylabel('North, m')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    return fig

def plot_errors(r_true: np.ndarray, r_est: np.ndarray,
                t: np.ndarray, title: str = "Errors"):
    err = np.linalg.norm(r_true - r_est, axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err)
    ax.set_xlabel('Time, s')
    ax.set_ylabel('Position error, m')
    ax.set_title(title)
    ax.grid(True)
    return fig
