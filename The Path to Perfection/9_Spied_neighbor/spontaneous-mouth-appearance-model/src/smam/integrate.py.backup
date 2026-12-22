"""Сводная интегрированная система."""
from __future__ import annotations

from dataclasses import dataclass

from . import (
    acoustics,
    birth,
    epidemiology,
    game,
    geometry,
    information,
    neuro,
    quantum,
    thermal,
)


@dataclass
class SimulationResult:
    p_tunnel: float
    entropy: float
    acoustic_duration: float
    tau_decoherence: float
    not_in_time: bool
    R0: float
    landauer: float


def run_full_model(cfg) -> SimulationResult:
    """Прогон сводной модели по всем уровням."""
    p_t = birth.tunneling_probability(cfg.mass, cfg.field_strength, cfg.hbar)
    dS = thermal.entropy_production(p_t, cfg.k_B)
    tau_ac = acoustics.acoustic_duration(cfg.radius, cfg.c_sound)
    tau_d = quantum.decoherence_time(cfg.mass, cfg.temperature, cfg.gamma)
    not_time = neuro.not_in_time_condition(cfg.tau_neuro, cfg.tau_motor, tau_ac)
    r0 = epidemiology.R0(cfg.beta, cfg.delta)
    E_land = information.landauer_cost(cfg.bits_created, cfg.temperature, cfg.k_B)
    return SimulationResult(
        p_tunnel=p_t,
        entropy=dS,
        acoustic_duration=tau_ac,
        tau_decoherence=tau_d,
        not_in_time=not_time,
        R0=r0,
        landauer=E_land,
    )
