"""Метрики. Определения L, E_s, eta_s — ДУБЛИКАТ (сессия), блок 4. Код — НОВОЕ."""
import numpy as np
from .model import Result
from .foot import foot_response


def _trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def compute_metrics(res: Result) -> dict:
    p = res.params
    t, F = res.t, res.Fg
    dF = np.gradient(F, t)
    imp = t <= 0.05
    Fs_el = F
    vs = res.vs
    w_in = _trapz(Fs_el * np.maximum(vs, 0.0), t)
    w_out = _trapz(Fs_el * np.maximum(-vs, 0.0), t)
    e_diss = _trapz(p.c_s * vs ** 2 * (res.ds > 0), t)
    fr = foot_response(res)
    k_leg_peak = float(np.max(res.Fleg) / max(np.max(res.dL), 1e-9))
    bw = p.body_mass * p.g
    return {
        "peak_force_N": float(F.max()),
        "peak_force_BW": float(F.max() / bw),
        "impact_peak_N": float(F[imp].max()),
        "loading_rate_N_s": float(dF.max()),
        "contact_time_s": float(t[-1]),
        "leg_stiffness_N_m": k_leg_peak,
        "shoe_return_fraction": float(w_out / w_in) if w_in > 0 else float("nan"),
        "shoe_dissipated_J": e_diss,
        "activation_mean": float(np.mean(res.a)),
        "activation_integral_s": _trapz(res.a ** 2, t),
        "fascia_peak_tension_N": float(fr.fascia_tension.max()),
        "fascia_peak_energy_J": float(fr.fascia_energy.max()),
        "mtp_muscle_torque_peak_Nm": float(fr.tau_muscle.max()),
        "mtp_shoe_torque_peak_Nm": float(fr.tau_shoe.max()),
        "mtp_theta_peak_deg": float(np.degrees(fr.theta.max())),
    }
