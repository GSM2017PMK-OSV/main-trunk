"""Демо роя: консенсус + формация."""

import matplotlib.pyplot as plt
import numpy as np
from navsim import EKF, Config
from navsim.swarm import (Agent, comm_graph, connectivity, consensus_ekf,
                          formation_offsets, laplacian, neighbors_list)
from navsim.viz import plot_swarm

cfg = Config()
rng = np.random.default_rng(cfg.seed)

n = cfg.n_agents
offsets = formation_offsets("circle", n, spacing=30.0)

agents = []
for i in range(n):
    x0 = np.zeros(18)
    x0[0:3] = offsets[i] + np.array([0.0, 0.0, -20.0])
    P0 = np.eye(18) * 1.0
    ekf = EKF(x0, P0, cfg.sigma_gyro, cfg.sigma_accel, 1e-5, 1e-4)
    agents.append(Agent(i, ekf, offsets[i]))

t = np.arange(0, cfg.duration, cfg.dt)
histories = [[] for _ in range(n)]

for k in range(len(t)):
    for agent in agents:
        # Простое управление к желаемой позиции формации
        target = np.array(
            [
                50 * np.cos(0.1 * t[k]) + agent.desired_offset[0],
                50 * np.sin(0.1 * t[k]) + agent.desired_offset[1],
                -20.0,
            ]
        )
        v_des = 0.5 * (target - agent.r)
        accel_cmd = 0.5 * (v_des - agent.v)

        omega_cmd = np.array([0.0, 0.0, 0.05])
        imu_omega = omega_cmd + 1e-3 * rng.standard_normal(3)
        imu_accel = accel_cmd + 1e-2 * rng.standard_normal(3)
        agent.step_predict(imu_omega, imu_accel, cfg.dt)

    # Граф связи
    positions = np.array([a.r for a in agents])
    A = comm_graph(positions, cfg.comm_range)
    neighbors = neighbors_list(A)
    for a, nb in zip(agents, neighbors):
        a.neighbors = nb

    # Консенсус каждые 50 шагов
    if k % 50 == 0 and k > 0:
        consensus_ekf(agents, iters=cfg.consensus_iters)

    for i, a in enumerate(agents):
        histories[i].append(a.r.copy())

histories = [np.array(h) for h in histories]

fig1 = plot_swarm(histories, "Swarm formation")
L = laplacian(A)
printtttt(f"Connectivity λ_2 = {connectivity(L):.4f}")
plt.show()
