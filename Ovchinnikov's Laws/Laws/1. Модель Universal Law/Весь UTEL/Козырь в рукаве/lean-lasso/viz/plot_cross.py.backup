"""Визуализация креста: траектории 4 концов + зоны риска."""

import os

import config as cfg
import matplotlib.pyplot as plt
import numpy as np
from model.cross import InflatableCross


def plot_cross(out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg.SEED)
    c = InflatableCross(
        arm_length=0.15,
        arm_radius=0.03,
        mass=0.006,
        pressure=cfg.BALLOON_PRESSURE,
        thickness=cfg.FILM_THICKNESS,
        strength=cfg.FILM_STRENGTH,
        contact_length=cfg.CONTACT_LENGTH,
        theta=cfg.THETA,
        sigma=cfg.SIGMA,
        rng=rng,
    )

    n = int(cfg.T_END / cfg.DT)
    traj = np.zeros((n, 4, 3))
    omegas = np.zeros(n)
    for i in range(n):
        c.step(cfg.DT)
        traj[i] = c.capture_points()
        omegas[i] = np.linalg.norm(c.omega)

    fig = plt.figure(figsize=(14, 5))

    ax1 = fig.add_subplot(121, projection="3d")
    colors = ["tomato", "steelblue", "seagreen", "gold"]
    labels = ["+X", "−X", "+Z", "−Z"]
    for k in range(4):
        ax1.plot(traj[:, k, 0], traj[:, k, 1], traj[:, k, 2], color=colors[k], lw=0.8, label=labels[k])
    ax1.set_title("Траектории 4 концов креста")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1.legend()

    ax2 = fig.add_subplot(122)
    ax2.plot(np.arange(n) * cfg.DT, omegas)
    ax2.axhline(0.2 * omegas.max(), color="r", ls="--", label="порог тихой фазы")
    ax2.set_title("|ω| — хаотичность выше из-за анизотропии")
    ax2.set_xlabel("t, с")
    ax2.set_ylabel("|ω|, рад/с")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "cross_trajectory.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return path
