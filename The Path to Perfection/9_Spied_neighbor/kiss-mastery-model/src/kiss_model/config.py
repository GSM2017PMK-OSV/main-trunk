"""Configuration dataclass for the model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    # Head dynamics
    zeta: float = 0.5          # damping ratio
    omega0: float = 1.0        # natural frequency, rad/s
    t_end: float = 20.0        # simulation horizon, s
    dt: float = 0.01

    # Saliva
    q_production: float = 0.05  # ml/s
    q_exchange: float = 0.02    # ml/s

    # Kuramoto synchronization
    omega_a: float = 1.0
    omega_b: float = 1.2
    coupling_k: float = 0.5

    # PD control
    kp: float = 2.0
    kd: float = 1.5
