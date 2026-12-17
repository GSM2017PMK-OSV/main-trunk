"""Константы и конфигурация."""
from dataclasses import dataclass, field
import numpy as np

# WGS-84
WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014
OMEGA_IE = 7.292115e-5  # рад/с
GRAVITY = 9.80665

@dataclass
class Config:
    seed: int = 42
    dt: float = 0.01                 # шаг IMU, с
    duration: float = 60.0           # длительность симуляции, с
    sigma_gyro: float = 1e-3         # рад/с/√Гц
    sigma_accel: float = 1e-2        # м/с²/√Гц
    sigma_rtk: float = 0.01          # м
    sigma_dvl: float = 0.02          # м/с
    sigma_echo: float = 0.5          # м
    sigma_usbl_range: float = 0.1    # м
    sigma_usbl_bearing: float = 0.01 # рад
    sigma_lbl_range: float = 0.1     # м
    depth_seafloor: float = -50.0    # м (NED)
    n_agents: int = 4
    comm_range: float = 200.0        # м
    consensus_eps: float = 0.2
    consensus_iters: int = 3
