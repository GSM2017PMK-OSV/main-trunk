"""Пороговые условия и расчёт времени смерти."""

import numpy as np
from .model import SimulationResult


def _first_crossing(t, y, threshold, below=True):
    if below:
        idx = np.where(y < threshold)[0]
    else:
        idx = np.where(y > threshold)[0]
    if idx.size == 0:
        return None
    return float(t[idx[0]])


def death_time(res: SimulationResult) -> dict:
    p = res.params
    t_N = _first_crossing(res.t, res.theta_A, p.theta_crit, below=True)
    t_C = _first_crossing(res.t, res.F, p.F_crit, below=True)
    t_T = _first_crossing(res.t, res.M, p.M_crit, below=True)

    candidates = {k: v for k, v in
                  {"neuro": t_N, "coag": t_C, "tissue": t_T}.items()
                  if v is not None}
    if not candidates:
        return {"t_death": None, "cause": None, "details": {"neuro": t_N, "coag": t_C, "tissue": t_T}}

    cause = min(candidates, key=candidates.get)
    return {
        "t_death": candidates[cause],
        "cause": cause,
        "details": {"neuro": t_N, "coag": t_C, "tissue": t_T},
    }


def lethal_doses_in_bite(dose_mg: float, params) -> float:
    lethal = params.lethal_dose_human_mg
    return dose_mg / lethal
