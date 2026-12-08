"""Динамика эфира: «хочу ещё и ещё».

Модель вдохновлена:
  - уравнением Орнштейна–Уленбека (релаксация с шумом),
  - логистической кривой насыщения,
  - принципом «гедонистической адаптации»: каждый пик поднимает планку.

Ключевая идея: после каждого акта трансформации
  excitation ↑, cycles_completed ↑, craving ↑ (парадоксально!).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aether_ontology import Aether, AetherState


@dataclass
class AetherParams:
    """Параметры динамики эфира."""

    arousal_rate: float = 1.5  # скорость возбуждения при переходе
    decay_rate: float = 0.3  # затухание после пика
    craving_gain: float = 0.7  # прирост желания после акта
    craving_decay: float = 0.1  # затухание желания
    peak_threshold: float = 0.8  # порог пикового состояния
    satiation_threshold: float = 0.3


def arouse(aether: Aether, p: AetherParams, dt: float = 0.1) -> Aether:
    """Возбуждение эфира при начале перехода."""
    excitation = min(1.0, aether.excitation + p.arousal_rate * dt)
    state = AetherState.PEAK if excitation >= p.peak_threshold else AetherState.AROUSED
    return aether.model_copy(
        update={
            "excitation": excitation,
            "state": state,
        }
    )


def complete_cycle(aether: Aether, p: AetherParams) -> Aether:
    """Завершение акта трансформации: пик → насыщение → новое желание."""
    # после пика — насыщение
    excitation = max(0.0, aether.excitation - p.decay_rate)
    cycles = aether.cycles_completed + 1

    # гедонистическая адаптация: желание растёт с числом циклов
    craving = min(1.0, aether.craving + p.craving_gain * (1.0 - aether.craving))

    if craving >= 0.5:
        state = AetherState.CRAVING
    elif excitation <= p.satiation_threshold:
        state = AetherState.SATIATED
    else:
        state = AetherState.AROUSED

    return aether.model_copy(
        update={
            "excitation": excitation,
            "cycles_completed": cycles,
            "craving": craving,
            "state": state,
        }
    )


def decay(aether: Aether, p: AetherParams, dt: float = 0.1) -> Aether:
    """Естественное затухание желания со временем."""
    craving = max(0.0, aether.craving - p.craving_decay * dt)
    state = AetherState.DORMANT if craving < 0.1 and aether.excitation < 0.1 else aether.state
    return aether.model_copy(update={"craving": craving, "state": state})


def simulate_nymphomania(
    n_cycles: int = 10,
    p: AetherParams | None = None,
    seed: int = 42,
) -> list[Aether]:
    """Симуляция «нимфомании перехода»: каждый цикл требует нового.

    Возвращает траекторию состояний эфира.
    """
    p = p or AetherParams()
    rng = np.random.default_rng(seed)
    a = Aether()
    traj = [a]
    for _ in range(n_cycles):
        a = arouse(a, p)
        # шум: иногда переход «не удаётся»
        if rng.random() < 0.1:
            a = decay(a, p)
            traj.append(a)
            continue
        a = complete_cycle(a, p)
        traj.append(a)
    return traj


def craving_curve(n: int = 20, p: AetherParams | None = None) -> np.ndarray:
    """Кривая желания: асимптотически растёт к 1 (нимфомания)."""
    p = p or AetherParams()
    c = 0.0
    out = []
    for _ in range(n):
        c = min(1.0, c + p.craving_gain * (1.0 - c))
        out.append(c)
    return np.array(out)
