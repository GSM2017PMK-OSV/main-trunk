"""Траектория точки захвата шара."""

import os

import config as cfg
import matplotlib.pyplot as plt
import numpy as np
from model.balloon import Balloon


def plot_trajectory(out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg.SEED)
    b = Balloon(
        cfg.BALLOON_MASS,
        cfg.BALLOON_RADIUS,
        cfg.BALLOON_PRESSURE,
        cfg.FILM_THICKNESS,
        cfg.FILM_STRENGTH,
        cfg.CONTACT_LENGTH,
        cfg.THETA,
        cfg.SIGMA,
        rng=rng,
    )

    xs, ys, zs, omegas = [], [], [], []
    for _ in range(int(cfg.T_END / cfg.DT)):
        b.step(cfg.DT)
        p = b.capture_point()
        xs.append(p[0])
        ys.append(p[1])
        zs.append(p[2])
        omegas.append(np.linalg.norm(b.omega))

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot(xs, ys, zs, lw=0.8)
    ax1.set_title("Траектория точки захвата")
    ax1.set_xlabel("x, м")
    ax1.set_ylabel("y, м")
    ax1.set_zlabel("z, м")

    ax2 = fig.add_subplot(122)
    ax2.plot(np.arange(len(omegas)) * cfg.DT, omegas)
    ax2.axhline(0.2 * max(omegas), color="r", ls="--", label="порог тихой фазы")
    ax2.set_title("Модуль угловой скорости |ω|")
    ax2.set_xlabel("t, с")
    ax2.set_ylabel("|ω|, рад/с")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "trajectory.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return path
